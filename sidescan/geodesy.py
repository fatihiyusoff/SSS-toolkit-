"""Geodesy core: ellipsoids, map projection, datum shifts, geodesics and route chainage.

This module is the GUI-free geodetic foundation for the survey suite. It needs only numpy and
scipy (no pyproj, no GDAL) and imports nothing from the rest of the package, so side scan,
sub-bottom, magnetometer and multibeam tools can all share it.

What is in here
---------------
1. :class:`Ellipsoid` and a small registry (WGS 84, GRS 1980, Everest 1830 Modified, ...).
2. :class:`TransverseMercator`: forward and inverse on any ellipsoid with a free central
   meridian, scale, false easting/northing and latitude of origin, plus grid convergence and
   point scale. UTM is simply one parameter set (:func:`utm_projection`), with the Norway and
   Svalbard zone exceptions in :func:`utm_zone`.
3. Geodetic <-> Earth-centred (ECEF) conversion and the Helmert 7-parameter shift in both the
   position-vector and the coordinate-frame sign conventions (:class:`HelmertParams`).
4. :class:`Geodesic`: the shortest line on an ellipsoid between two points (inverse problem)
   and walking a given distance along a given heading (direct problem), and :class:`Route`
   for cumulative distance (KP) along a latitude/longitude polyline and the position at a KP.
5. :class:`CustomCRS`: a small, validated, JSON-saveable coordinate system definition shaped so
   it can be exported to PROJJSON.

Conventions
-----------
Angles are degrees at the public interface, distances metres (KP in kilometres). Latitude is
north-positive, longitude east-positive, azimuth clockwise from true north. Functions accept
scalars or numpy arrays unless stated.

Honesty notes (what has and has not been verified)
--------------------------------------------------
* Ellipsoid constants were read from the EPSG registry mirror (epsg.io), see each entry.
* The Kruger series coefficients ``alpha_j`` and ``beta_j`` are the published rational
  polynomials of Karney (2011, Geodesy 85, 475-485, Eqs. 35-36) to order n**6; the tests
  re-derive them independently by numerical Fourier analysis.
* NO national datum-shift parameters are stored here. For GDM2000 (Malaysia) against
  WGS 84 / ITRF the user must enter the official values from JUPEM (or their client's survey
  specification) through :class:`HelmertParams`.
* Geodesic code follows Karney's 2013 formulation (auxiliary sphere, Clairaut constant) but
  evaluates the three integrals by Gauss-Legendre quadrature instead of his Fourier series and
  solves the inverse problem with a bracketed Newton iteration; it is not a line-by-line port.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import ellipe, ellipeinc

__all__ = [
    "Ellipsoid", "WGS84", "GRS80", "WGS72", "AIRY_1830", "CLARKE_1880_RGS",
    "EVEREST_1830_MODIFIED", "EVEREST_1830_1967", "EVEREST_1830_RSO_1969", "ELLIPSOIDS",
    "get_ellipsoid",
    "TransverseMercator", "UTM_K0", "utm_zone", "utm_latitude_band", "utm_central_meridian",
    "utm_zones_spanned", "utm_projection", "utm_epsg", "latlon_to_utm", "utm_to_latlon",
    "geodetic_to_ecef", "ecef_to_geodetic",
    "HelmertParams", "geocentric_translation", "transform_geodetic",
    "Geodesic", "Route", "route_length", "cumulative_distance",
    "TMParams", "CustomCRS", "CRS_FORMAT",
]

_TINY = 1.5e-154


def _wrap180(x):
    """Wrap degrees into [-180, 180)."""
    return (np.asarray(x, dtype=float) + 180.0) % 360.0 - 180.0


def _out(x):
    """0-d array -> numpy scalar, so scalar in gives scalar out."""
    return x[()] if isinstance(x, np.ndarray) and x.ndim == 0 else x


# ---------------------------------------------------------------------------------------------
# 1. Ellipsoids
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Ellipsoid:
    """A reference ellipsoid of revolution, defined by semi-major axis and inverse flattening.

    ``inv_f = math.inf`` makes a sphere. Values that are physically impossible are rejected:
    a must be positive and finite and 1/f must be at least 100 (flattening up to 1 percent,
    Earth is 0.34 percent, Mars 0.59 percent); the series in this module are tuned for that.
    """

    name: str
    a: float
    inv_f: float = math.inf
    epsg_code: Optional[int] = None

    def __post_init__(self):
        a = float(self.a)
        inv_f = float(self.inv_f)
        if not (math.isfinite(a) and a > 0.0):
            raise ValueError(f"ellipsoid semi-major axis must be positive and finite, got {self.a!r}")
        if math.isnan(inv_f) or not (inv_f >= 100.0):
            raise ValueError(f"ellipsoid inverse flattening must be >= 100 (or inf for a sphere), got {self.inv_f!r}")
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "inv_f", inv_f)

    @classmethod
    def from_axes(cls, name: str, a: float, b: float, epsg_code: Optional[int] = None) -> "Ellipsoid":
        """Build from semi-major and semi-minor axes."""
        if not (math.isfinite(a) and math.isfinite(b) and 0 < b <= a):
            raise ValueError("need 0 < b <= a")
        return cls(name, a, math.inf if a == b else a / (a - b), epsg_code)

    @property
    def f(self) -> float:
        return 0.0 if math.isinf(self.inv_f) else 1.0 / self.inv_f

    @property
    def b(self) -> float:
        return self.a * (1.0 - self.f)

    @property
    def e2(self) -> float:
        """First eccentricity squared."""
        f = self.f
        return f * (2.0 - f)

    @property
    def ep2(self) -> float:
        """Second eccentricity squared."""
        return self.e2 / (1.0 - self.e2)

    @property
    def n(self) -> float:
        """Third flattening (a-b)/(a+b)."""
        f = self.f
        return f / (2.0 - f)

    @property
    def rectifying_radius(self) -> float:
        """Radius of the sphere with the same meridian length: A = 2a/pi * E(e^2)."""
        return self.a * 2.0 / math.pi * float(ellipe(self.e2))

    def meridian_arc(self, lat):
        """Distance along a meridian from the equator to latitude ``lat`` (degrees), metres."""
        phi = np.radians(np.asarray(lat, dtype=float))
        e2 = self.e2
        s, c = np.sin(phi), np.cos(phi)
        return _out(self.a * (ellipeinc(phi, e2) - e2 * s * c / np.sqrt(1.0 - e2 * s * s)))

    def rectifying_latitude(self, lat):
        """Rectifying latitude mu in radians: mu = (pi/2) * meridian_arc / quadrant."""
        phi = np.radians(np.asarray(lat, dtype=float))
        e2 = self.e2
        s, c = np.sin(phi), np.cos(phi)
        arc = ellipeinc(phi, e2) - e2 * s * c / np.sqrt(1.0 - e2 * s * s)
        return _out(0.5 * math.pi * arc / float(ellipe(e2)))

    def latitude_from_meridian_arc(self, arc):
        """Inverse of :meth:`meridian_arc`: latitude (degrees) at a meridian distance (metres)."""
        arc = np.asarray(arc, dtype=float)
        e2 = self.e2
        quad = self.a * float(ellipe(e2))
        phi = 0.5 * math.pi * arc / quad  # first guess: rectifying latitude
        for _ in range(8):
            s, c = np.sin(phi), np.cos(phi)
            m = self.a * (ellipeinc(phi, e2) - e2 * s * c / np.sqrt(1.0 - e2 * s * s))
            dm = self.a * (1.0 - e2) / (1.0 - e2 * s * s) ** 1.5
            phi = phi - (m - arc) / dm
        return _out(np.degrees(phi))

    def to_dict(self) -> dict:
        d = {"name": self.name}
        if math.isinf(self.inv_f):
            d["radius"] = self.a
        else:
            d["semi_major_axis"] = self.a
            d["inverse_flattening"] = self.inv_f
        if self.epsg_code is not None:
            d["epsg_code"] = self.epsg_code
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Ellipsoid":
        """Accepts the PROJJSON key names (semi_major_axis, inverse_flattening, radius)."""
        if "radius" in d:
            return cls(str(d.get("name", "sphere")), float(d["radius"]), math.inf, d.get("epsg_code"))
        if "semi_major_axis" not in d:
            raise ValueError("ellipsoid needs 'semi_major_axis' (and 'inverse_flattening') or 'radius'")
        if "inverse_flattening" in d:
            return cls(str(d.get("name", "ellipsoid")), float(d["semi_major_axis"]),
                       float(d["inverse_flattening"]), d.get("epsg_code"))
        if "semi_minor_axis" in d:
            return cls.from_axes(str(d.get("name", "ellipsoid")), float(d["semi_major_axis"]),
                                 float(d["semi_minor_axis"]), d.get("epsg_code"))
        raise ValueError("ellipsoid needs 'inverse_flattening' or 'semi_minor_axis'")


# Every constant below was read on the EPSG registry mirror epsg.io (ellipsoid pages) in the
# session that wrote this module; the GN 7-2 Airy example independently shows 299.32496.
WGS84 = Ellipsoid("WGS 84", 6378137.0, 298.257223563, 7030)
GRS80 = Ellipsoid("GRS 1980", 6378137.0, 298.257222101, 7019)
WGS72 = Ellipsoid("WGS 72", 6378135.0, 298.26, 7043)
AIRY_1830 = Ellipsoid("Airy 1830", 6377563.396, 299.3249646, 7001)
CLARKE_1880_RGS = Ellipsoid("Clarke 1880 (RGS)", 6378249.145, 293.465, 7012)
EVEREST_1830_MODIFIED = Ellipsoid("Everest 1830 Modified", 6377304.063, 300.8017, 7018)  # Kertau 1968
EVEREST_1830_1967 = Ellipsoid("Everest 1830 (1967 Definition)", 6377298.556, 300.8017, 7016)  # Timbalai 1948
EVEREST_1830_RSO_1969 = Ellipsoid("Everest 1830 (RSO 1969)", 6377295.664, 300.8017, 7056)

ELLIPSOIDS: Dict[str, Ellipsoid] = {e.name: e for e in (
    WGS84, GRS80, WGS72, AIRY_1830, CLARKE_1880_RGS, EVEREST_1830_MODIFIED, EVEREST_1830_1967,
    EVEREST_1830_RSO_1969)}


def get_ellipsoid(key) -> Ellipsoid:
    """Look an ellipsoid up by registry name (case-insensitive) or EPSG code."""
    for e in ELLIPSOIDS.values():
        if key == e.epsg_code or (isinstance(key, str) and key.strip().lower() == e.name.lower()):
            return e
    raise KeyError(f"unknown ellipsoid {key!r}; known: {sorted(ELLIPSOIDS)}")


# ---------------------------------------------------------------------------------------------
# 2. Transverse Mercator (Kruger / Karney series) and UTM
# ---------------------------------------------------------------------------------------------
def _poly(n: float, coeffs: Sequence[Tuple[float, int]]) -> float:
    return sum(c * n ** p for c, p in coeffs)


# Karney (2011) Eq. 35 and 36, as printed (rational coefficients of n^k). The alpha_4 n^5
# term is -179/168: the fetched copy of the paper showed "179/178", which the independent
# numerical Fourier analysis in the tests rejects.
_ALPHA_TERMS = (
    ((1 / 2, 1), (-2 / 3, 2), (5 / 16, 3), (41 / 180, 4), (-127 / 288, 5), (7891 / 37800, 6)),
    ((13 / 48, 2), (-3 / 5, 3), (557 / 1440, 4), (281 / 630, 5), (-1983433 / 1935360, 6)),
    ((61 / 240, 3), (-103 / 140, 4), (15061 / 26880, 5), (167603 / 181440, 6)),
    ((49561 / 161280, 4), (-179 / 168, 5), (6601661 / 7257600, 6)),
    ((34729 / 80640, 5), (-3418889 / 1995840, 6)),
    ((212378941 / 319334400, 6),),
)
_BETA_TERMS = (
    ((1 / 2, 1), (-2 / 3, 2), (37 / 96, 3), (-1 / 360, 4), (-81 / 512, 5), (96199 / 604800, 6)),
    ((1 / 48, 2), (1 / 15, 3), (-437 / 1440, 4), (46 / 105, 5), (-1118711 / 3870720, 6)),
    ((17 / 480, 3), (-37 / 840, 4), (-209 / 4480, 5), (5569 / 90720, 6)),
    ((4397 / 161280, 4), (-11 / 504, 5), (-830251 / 7257600, 6)),
    ((4583 / 161280, 5), (-108847 / 3991680, 6)),
    ((20648693 / 638668800, 6),),
)
_MAX_DLON_DEG = 60.0  # beyond this the series is no longer millimetre-accurate; refuse


def _kruger_alpha_beta(n: float):
    alpha = tuple(_poly(n, t) for t in _ALPHA_TERMS)
    beta = tuple(_poly(n, t) for t in _BETA_TERMS)
    return alpha, beta


class TransverseMercator:
    """Transverse Mercator projection on any ellipsoid (EPSG method 9807 family).

    Parameters: ``lon0`` central meridian (degrees), ``k0`` scale at the central meridian,
    ``fe``/``fn`` false easting/northing (metres), ``lat0`` latitude of origin (degrees).
    UTM is ``k0=0.9996, fe=500000, fn=0 (north) or 1e7 (south), lat0=0``.

    The maths is Kruger's series as extended by Karney (2011): geodetic latitude -> conformal
    latitude (closed form), a spherical transverse Mercator, then a short complex sine series
    in the third flattening n. Forward and inverse are exact inverses of each other to
    rounding error, and are millimetre-accurate (in practice nanometre) within 60 degrees
    of longitude of the central meridian; beyond that a ``ValueError`` is raised.
    """

    def __init__(self, ellipsoid: Ellipsoid = WGS84, lon0: float = 0.0, k0: float = 1.0,
                 fe: float = 0.0, fn: float = 0.0, lat0: float = 0.0):
        for nm, v in (("lon0", lon0), ("k0", k0), ("fe", fe), ("fn", fn), ("lat0", lat0)):
            if not math.isfinite(v):
                raise ValueError(f"{nm} must be finite, got {v!r}")
        if not -90.0 <= lat0 <= 90.0:
            raise ValueError("lat0 must be within -90..90 degrees")
        if not -180.0 <= lon0 <= 180.0:
            raise ValueError("lon0 must be within -180..180 degrees")
        if not 0.5 <= k0 <= 1.5:
            raise ValueError("k0 must be within 0.5..1.5 (no real projection uses anything else)")
        self.ellipsoid = ellipsoid
        self.lon0, self.k0, self.fe, self.fn, self.lat0 = float(lon0), float(k0), float(fe), float(fn), float(lat0)
        self._e = math.sqrt(ellipsoid.e2)
        self._A = ellipsoid.rectifying_radius
        self._alpha, self._beta = _kruger_alpha_beta(ellipsoid.n)
        # rectifying latitude of the origin, through the same series as the forward map so
        # forward(lat0, lon0) returns (fe, fn) to rounding error
        chi0 = self._chi(np.radians(self.lat0))
        mu0 = chi0
        for j, a in enumerate(self._alpha, start=1):
            mu0 = mu0 + a * math.sin(2 * j * chi0)
        self._mu0 = float(mu0)

    # -- helpers ----------------------------------------------------------------------------
    def _tan_chi(self, phi):
        s = np.sin(phi)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return np.sinh(np.arctanh(s) - self._e * np.arctanh(self._e * s))

    def _chi(self, phi):
        return np.arctan(self._tan_chi(phi))

    def _phi_from_tau_prime(self, taup):
        """Geodetic tan(phi) from conformal tan(chi) by Newton iteration (Karney 2011, Eqs. 19-22)."""
        e2 = self._e ** 2
        taup = np.asarray(taup, dtype=float)
        tau = taup.copy()
        for _ in range(6):
            sig = np.sinh(self._e * np.arctanh(self._e * tau / np.hypot(1.0, tau)))
            taupa = np.hypot(1.0, sig) * tau - sig * np.hypot(1.0, tau)
            dtau = ((taup - taupa) * (1.0 + (1.0 - e2) * tau * tau)
                    / ((1.0 - e2) * np.hypot(1.0, tau) * np.hypot(1.0, taup)))
            tau = tau + dtau
        return tau

    # -- forward ----------------------------------------------------------------------------
    def forward_full(self, lat, lon):
        """Return ``(easting, northing, convergence_deg, scale)``.

        Convergence follows the EPSG/GeographicLib sign: positive east of the central meridian
        in the northern hemisphere, so  true azimuth = grid bearing + convergence.  (Geoscience
        Australia's manual uses the opposite sign.) Scale is the point scale factor k. Both are
        NaN exactly at a pole.
        """
        lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))
        dlon = _wrap180(lon - self.lon0)
        if np.any(np.abs(dlon) > _MAX_DLON_DEG):
            raise ValueError(f"longitude more than {_MAX_DLON_DEG:g} degrees from the central meridian "
                             f"({self.lon0:g}); the series is not accurate there")
        phi, lam = np.radians(lat), np.radians(dlon)
        t = self._tan_chi(phi)
        cl, sl = np.cos(lam), np.sin(lam)
        with np.errstate(invalid="ignore", divide="ignore"):
            xip = np.arctan2(t, cl)
            etap = np.arcsinh(sl / np.hypot(t, cl))
            xi, eta = xip.copy(), etap.copy()
            dre = np.ones_like(xip)   # real part of dzeta/dzeta'
            dim = np.zeros_like(xip)  # imaginary part
            for j, a in enumerate(self._alpha, start=1):
                s2, c2 = np.sin(2 * j * xip), np.cos(2 * j * xip)
                sh, ch = np.sinh(2 * j * etap), np.cosh(2 * j * etap)
                xi += a * s2 * ch
                eta += a * c2 * sh
                dre += 2 * j * a * c2 * ch
                dim += 2 * j * a * s2 * sh   # minus the imaginary part of dzeta/dzeta'
        E = self.fe + self.k0 * self._A * eta
        N = self.fn + self.k0 * self._A * (xi - self._mu0)
        # convergence: sphere part atan(tan(xi')tanh(eta')) minus arg(dzeta/dzeta'), see docs/geodesy.md
        with np.errstate(invalid="ignore", divide="ignore"):
            gam = (np.arctan2(np.sin(xip) * np.sinh(etap), np.cos(xip) * np.cosh(etap))
                   + np.arctan2(dim, dre))
            e2 = self._e ** 2
            cphi = np.cos(phi)
            nu = self.ellipsoid.a / np.sqrt(1.0 - e2 * np.sin(phi) ** 2)
            scale = (self.k0 * self._A * np.hypot(dre, dim) * np.cosh(etap)
                     * (1.0 / np.hypot(1.0, t)) / (nu * cphi))
        scale = np.where(np.abs(np.abs(lat) - 90.0) < 1e-9, np.nan, scale)
        gam = np.where(np.abs(np.abs(lat) - 90.0) < 1e-9, np.nan, gam)
        return _out(E), _out(N), _out(np.degrees(gam)), _out(scale)

    def forward(self, lat, lon):
        """Geographic degrees -> ``(easting, northing)`` in metres."""
        E, N, _g, _k = self.forward_full(lat, lon)
        return E, N

    # -- inverse ----------------------------------------------------------------------------
    def inverse(self, E, N):
        """Grid metres -> ``(lat, lon)`` in degrees (longitude wrapped to -180..180)."""
        E, N = np.broadcast_arrays(np.asarray(E, dtype=float), np.asarray(N, dtype=float))
        eta = (E - self.fe) / (self.k0 * self._A)
        xi = (N - self.fn) / (self.k0 * self._A) + self._mu0
        xip, etap = xi.copy(), eta.copy()
        for j, b in enumerate(self._beta, start=1):
            xip -= b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
            etap -= b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
        # conformal latitude, then geodetic by Newton on tan
        chi = np.arcsin(np.clip(np.sin(xip) / np.cosh(etap), -1.0, 1.0))
        tau = self._phi_from_tau_prime(np.tan(chi))
        phi = np.arctan(tau)
        lam = np.arctan2(np.sinh(etap), np.cos(xip))
        if np.any(np.abs(np.degrees(lam)) > _MAX_DLON_DEG):
            raise ValueError(f"easting/northing is more than {_MAX_DLON_DEG:g} degrees of longitude from the "
                             "central meridian; the series is not accurate there")
        return _out(np.degrees(phi)), _out(_wrap180(self.lon0 + np.degrees(lam)))

    def __repr__(self):
        return (f"TransverseMercator({self.ellipsoid.name!r}, lon0={self.lon0}, k0={self.k0}, "
                f"fe={self.fe}, fn={self.fn}, lat0={self.lat0})")


# -- UTM ----------------------------------------------------------------------------------------
UTM_K0 = 0.9996
_BAND_LETTERS = "CDEFGHJKLMNPQRSTUVWX"  # 8-degree bands from 80S; X is 12 degrees (72-84N)


def utm_central_meridian(zone: int) -> float:
    """Central meridian (degrees) of UTM zone 1..60."""
    if not (1 <= int(zone) <= 60):
        raise ValueError("UTM zone must be 1..60")
    return -183.0 + 6.0 * int(zone)


def utm_zone(lat, lon, use_exceptions: bool = True):
    """UTM zone number (1..60) for a position, with the Norway and Svalbard exceptions.

    Exceptions (``use_exceptions=True``): between 56N and 64N, longitudes 3E..12E are zone 32
    instead of 31 (south-west Norway); between 72N and 84N zones 32, 34 and 36 are not used:
    0..9E is 31, 9..21E is 33, 21..33E is 35, 33..42E is 37. Lantmateriet confirms the 56-64N
    widening of zone 32; Wikipedia confirms the Svalbard widths (31 and 37 are 9 degrees wide,
    33 and 35 are 12); the exact longitude limits follow from those widths.
    """
    lat = np.asarray(lat, dtype=float)
    lon = _wrap180(lon)
    zone = np.floor((lon + 180.0) / 6.0).astype(int) + 1
    if use_exceptions:
        zone = np.where((lat >= 56.0) & (lat < 64.0) & (lon >= 3.0) & (lon < 12.0), 32, zone)
        sv = (lat >= 72.0) & (lat <= 84.0)
        zone = np.where(sv & (lon >= 0.0) & (lon < 9.0), 31, zone)
        zone = np.where(sv & (lon >= 9.0) & (lon < 21.0), 33, zone)
        zone = np.where(sv & (lon >= 21.0) & (lon < 33.0), 35, zone)
        zone = np.where(sv & (lon >= 33.0) & (lon < 42.0), 37, zone)
    return int(zone) if zone.ndim == 0 else zone


def utm_latitude_band(lat) -> str:
    """Military-grid latitude band letter C..X (80S to 84N). Scalar only."""
    lat = float(lat)
    if not -80.0 <= lat <= 84.0:
        raise ValueError("latitude outside the UTM range -80..84 degrees")
    return _BAND_LETTERS[min(int((lat + 80.0) // 8.0), 19)]


def utm_zones_spanned(lat, lon, use_exceptions: bool = True) -> List[int]:
    """Sorted list of the distinct UTM zones touched by a set of positions."""
    z = np.atleast_1d(utm_zone(np.asarray(lat, float), np.asarray(lon, float), use_exceptions))
    return sorted(int(v) for v in np.unique(z))


@lru_cache(maxsize=256)
def utm_projection(zone: int, north: bool = True, ellipsoid: Ellipsoid = WGS84) -> TransverseMercator:
    """The Transverse Mercator that defines UTM ``zone`` (1..60), hemisphere, on ``ellipsoid``."""
    return TransverseMercator(ellipsoid, utm_central_meridian(zone), UTM_K0, 500000.0,
                              0.0 if north else 10_000_000.0, 0.0)


def utm_epsg(zone: int, north: bool = True) -> int:
    """EPSG code of WGS 84 / UTM (326xx north, 327xx south)."""
    utm_central_meridian(zone)
    return (32600 if north else 32700) + int(zone)


def latlon_to_utm(lat, lon, zone: Optional[int] = None, north: Optional[bool] = None,
                  ellipsoid: Ellipsoid = WGS84):
    """Degrees -> UTM metres. Same call shape as ``sidescan.geo.latlon_to_utm``.

    Zone and hemisphere default to those of the median position (zone exceptions honoured).
    Returns ``(easting, northing, zone, north)``.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    if zone is None:
        zone = int(utm_zone(float(np.nanmedian(lat)), float(np.nanmedian(_wrap180(lon)))))
    if north is None:
        north = bool(np.nanmedian(lat) >= 0)
    E, N = utm_projection(int(zone), bool(north), ellipsoid).forward(lat, lon)
    return E, N, int(zone), bool(north)


def utm_to_latlon(E, N, zone: int, north: bool = True, ellipsoid: Ellipsoid = WGS84):
    """UTM metres -> ``(lat, lon)`` degrees."""
    return utm_projection(int(zone), bool(north), ellipsoid).inverse(E, N)


# ---------------------------------------------------------------------------------------------
# 3. ECEF and datum shifts
# ---------------------------------------------------------------------------------------------
def geodetic_to_ecef(lat, lon, h=0.0, ellipsoid: Ellipsoid = WGS84):
    """Geodetic degrees and ellipsoidal height (m) -> Earth-centred ``(X, Y, Z)`` in metres."""
    lat, lon, h = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float), np.asarray(h, float))
    phi, lam = np.radians(lat), np.radians(lon)
    s, c = np.sin(phi), np.cos(phi)
    nu = ellipsoid.a / np.sqrt(1.0 - ellipsoid.e2 * s * s)
    return (_out((nu + h) * c * np.cos(lam)), _out((nu + h) * c * np.sin(lam)),
            _out((nu * (1.0 - ellipsoid.e2) + h) * s))


def ecef_to_geodetic(x, y, z, ellipsoid: Ellipsoid = WGS84):
    """Earth-centred metres -> ``(lat, lon, h)`` (degrees, degrees, metres).

    Fixed-point iteration on latitude (each pass gains a factor e^2 = 0.0067, so 14 passes reach
    rounding error). Fine for any point above the Earth's core region; at the poles and on the
    rotation axis the longitude is returned as 0.
    """
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    e2, a = ellipsoid.e2, ellipsoid.a
    p = np.hypot(x, y)
    lam = np.arctan2(y, x)
    phi = np.arctan2(z, p * (1.0 - e2))
    for _ in range(14):
        s = np.sin(phi)
        nu = a / np.sqrt(1.0 - e2 * s * s)
        phi = np.arctan2(z + e2 * nu * s, p)
    s, c = np.sin(phi), np.cos(phi)
    h = p * c + z * s - a * np.sqrt(1.0 - e2 * s * s)
    return _out(np.degrees(phi)), _out(np.degrees(lam)), _out(h)


_ARCSEC = math.pi / (180.0 * 3600.0)
_CONVENTIONS = ("position_vector", "coordinate_frame")


@dataclass(frozen=True)
class HelmertParams:
    """Seven-parameter Helmert similarity transform on Earth-centred coordinates.

    Units: translations in metres, rotations in arc-seconds, scale difference in ppm (parts per
    million), exactly as EPSG publishes them. ``convention`` is the part everyone trips over:

    * ``"position_vector"`` (EPSG method 1033/9606, also called Bursa-Wolf): rotations are of
      the position vector, matrix ``[[1,-rz,ry],[rz,1,-rx],[-ry,rx,1]]``.
    * ``"coordinate_frame"`` (EPSG 1032/9607, Molodensky-Badekas style in many survey packages):
      rotations are of the axes, the transposed matrix. Same numbers with the rotation signs
      reversed.

    Feeding a set of parameters to the wrong convention flips the rotation and leaves an error
    of ``2 * r * R`` (about 31 m per arc-second of rotation at Earth's surface). Always record
    which convention the source document uses.

    Direction: the parameters take coordinates FROM the source datum TO the target datum. A
    plain 3-parameter shift is just all rotations and scale zero (:func:`geocentric_translation`).
    The matrix is the small-angle form used by EPSG, not a full orthogonal rotation.

    No national parameters are stored anywhere in this package. Official values (e.g. JUPEM's
    GDM2000 to WGS 84 / ITRF) must be entered by the user from the authoritative document.
    """

    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0
    ds_ppm: float = 0.0
    convention: str = "position_vector"
    name: str = ""

    def __post_init__(self):
        if self.convention not in _CONVENTIONS:
            raise ValueError(f"convention must be one of {_CONVENTIONS}, got {self.convention!r}")
        for nm in ("tx", "ty", "tz", "rx", "ry", "rz", "ds_ppm"):
            v = float(getattr(self, nm))
            if not math.isfinite(v):
                raise ValueError(f"{nm} must be finite")
            object.__setattr__(self, nm, v)
        # generous hard limits: far outside anything real, so they only catch unit/typo disasters
        if max(abs(self.tx), abs(self.ty), abs(self.tz)) > 1.0e6:
            raise ValueError("translation larger than 1000 km is not a datum shift")
        if max(abs(self.rx), abs(self.ry), abs(self.rz)) > 3600.0:
            raise ValueError("rotation larger than 3600 arc-seconds (one degree) is not a datum shift")
        if abs(self.ds_ppm) > 1.0e4:
            raise ValueError("scale difference larger than 10000 ppm is not a datum shift")

    # -- matrices ---------------------------------------------------------------------------
    def _rotation(self) -> np.ndarray:
        rx, ry, rz = self.rx * _ARCSEC, self.ry * _ARCSEC, self.rz * _ARCSEC
        r = np.array([[1.0, -rz, ry], [rz, 1.0, -rx], [-ry, rx, 1.0]])
        return r if self.convention == "position_vector" else r.T

    def _m(self) -> float:
        return 1.0 + self.ds_ppm * 1e-6

    # -- application ------------------------------------------------------------------------
    def apply(self, x, y, z):
        """Source-datum ``(X, Y, Z)`` -> target-datum ``(X, Y, Z)``."""
        x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        v = np.stack([x, y, z], axis=-1)
        out = np.array([self.tx, self.ty, self.tz]) + self._m() * (v @ self._rotation().T)
        return _out(out[..., 0]), _out(out[..., 1]), _out(out[..., 2])

    def apply_inverse(self, x, y, z):
        """Exact inverse of :meth:`apply` (target -> source), by inverting the matrix."""
        x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        v = np.stack([x, y, z], axis=-1) - np.array([self.tx, self.ty, self.tz])
        out = (v / self._m()) @ np.linalg.inv(self._rotation()).T
        return _out(out[..., 0]), _out(out[..., 1]), _out(out[..., 2])

    def reversed(self) -> "HelmertParams":
        """The parameter set with every sign flipped, which is how EPSG defines the reverse
        operation. It is only an approximation of the exact inverse: the neglected second-order
        terms are about translation x rotation, which is centimetres for a few hundred metres of
        translation and a few arc-seconds of rotation. Use :meth:`apply_inverse` when it matters."""
        return HelmertParams(-self.tx, -self.ty, -self.tz, -self.rx, -self.ry, -self.rz,
                             -self.ds_ppm, self.convention, self.name)

    def to_convention(self, convention: str) -> "HelmertParams":
        """Same transformation expressed in the other sign convention (rotation signs flipped)."""
        if convention not in _CONVENTIONS:
            raise ValueError(f"convention must be one of {_CONVENTIONS}")
        if convention == self.convention:
            return self
        return HelmertParams(self.tx, self.ty, self.tz, -self.rx, -self.ry, -self.rz,
                             self.ds_ppm, convention, self.name)

    def warnings(self) -> List[str]:
        """Soft sanity warnings (not errors): things that are legal but usually mean a typo."""
        w = []
        if max(abs(self.rx), abs(self.ry), abs(self.rz)) > 10.0:
            w.append("a rotation above 10 arc-seconds is unusual; check it is not milli-arc-seconds or microradians")
        if max(abs(self.tx), abs(self.ty), abs(self.tz)) > 2000.0:
            w.append("a translation above 2 km is unusual for a datum shift")
        if abs(self.ds_ppm) > 100.0:
            w.append("a scale difference above 100 ppm is unusual")
        return w

    def to_dict(self) -> dict:
        return {"tx_m": self.tx, "ty_m": self.ty, "tz_m": self.tz, "rx_arcsec": self.rx,
                "ry_arcsec": self.ry, "rz_arcsec": self.rz, "scale_ppm": self.ds_ppm,
                "convention": self.convention, "name": self.name}

    @classmethod
    def from_dict(cls, d: dict) -> "HelmertParams":
        return cls(float(d.get("tx_m", 0.0)), float(d.get("ty_m", 0.0)), float(d.get("tz_m", 0.0)),
                   float(d.get("rx_arcsec", 0.0)), float(d.get("ry_arcsec", 0.0)),
                   float(d.get("rz_arcsec", 0.0)), float(d.get("scale_ppm", 0.0)),
                   str(d.get("convention", "position_vector")), str(d.get("name", "")))


def geocentric_translation(dx: float, dy: float, dz: float, name: str = "") -> HelmertParams:
    """A plain 3-parameter shift (translation only), as a :class:`HelmertParams`."""
    return HelmertParams(dx, dy, dz, name=name)


def transform_geodetic(lat, lon, h, src: Ellipsoid, dst: Ellipsoid, params: Optional[HelmertParams]):
    """Geodetic on ``src`` -> Earth-centred -> Helmert -> geodetic on ``dst``.

    ``params=None`` skips the shift (only the ellipsoid changes, i.e. identical datums).
    """
    x, y, z = geodetic_to_ecef(lat, lon, h, src)
    if params is not None:
        x, y, z = params.apply(x, y, z)
    return ecef_to_geodetic(x, y, z, dst)


# ---------------------------------------------------------------------------------------------
# 4. Geodesics and routes
# ---------------------------------------------------------------------------------------------
_GL_X, _GL_W = np.polynomial.legendre.leggauss(14)
_PERIOD_PTS = 64


def _sincosd(x: float) -> Tuple[float, float]:
    """sin and cos of an angle in degrees, exact at multiples of 90."""
    r = math.fmod(x, 360.0)
    q = int(round(r / 90.0))
    r -= 90.0 * q
    s, c = math.sin(math.radians(r)), math.cos(math.radians(r))
    q &= 3
    if q == 0:
        return s, c
    if q == 1:
        return c, -s
    if q == 2:
        return -s, -c
    return -c, s


def _integrals(k2: float, f: float, a: float, b: float) -> Tuple[float, float, float]:
    """Integrals over sigma in [a, b] (b >= a) of  w,  k2 sin^2/w,  (2-f)/(1+(1-f)w),  w = sqrt(1+k2 sin^2)."""
    length = b - a
    tot = np.zeros(3)
    q = int(length // math.pi)
    if q:
        t = (np.arange(_PERIOD_PTS) + 0.5) * (math.pi / _PERIOD_PTS)  # midpoint rule, spectrally exact per period
        s2 = np.sin(t) ** 2
        w = np.sqrt(1.0 + k2 * s2)
        per = (math.pi / _PERIOD_PTS) * np.array([w.sum(), (k2 * s2 / w).sum(), ((2.0 - f) / (1.0 + (1.0 - f) * w)).sum()])
        tot += q * per
        a = a + q * math.pi
    if b > a:
        h = 0.5 * (b - a)
        t = 0.5 * (a + b) + h * _GL_X
        s2 = np.sin(t) ** 2
        w = np.sqrt(1.0 + k2 * s2)
        wt = h * _GL_W
        tot += np.array([(wt * w).sum(), (wt * k2 * s2 / w).sum(), (wt * (2.0 - f) / (1.0 + (1.0 - f) * w)).sum()])
    return float(tot[0]), float(tot[1]), float(tot[2])


def _omega_minus_sigma(salp0: float, s: float, c: float) -> float:
    """omega - sigma on the auxiliary sphere, tan(omega) = sin(alpha0) tan(sigma).

    Takes sin(sigma) and cos(sigma) rather than sigma itself: near the poles the answer changes
    very fast with sigma, and going through the angle would throw away the digits that matter.
    Bounded and pi-periodic, so it also works for lines that wind around the ellipsoid.
    """
    return math.atan2((salp0 - 1.0) * s * c, c * c + salp0 * s * s)


def _reduced(ell: Ellipsoid, lat_deg: float) -> Tuple[float, float]:
    """sin and cos of the reduced latitude, tan(beta) = (1-f) tan(phi)."""
    s, c = _sincosd(lat_deg)
    s *= 1.0 - ell.f
    h = math.hypot(s, c)
    s, c = s / h, c / h
    return s, max(c, _TINY)


class Geodesic:
    """Geodesics (shortest lines) on an ellipsoid: the inverse and direct problems.

    ``inverse(lat1, lon1, lat2, lon2)`` gives the length and the azimuth at each end.
    ``direct(lat1, lon1, azi1, s12)`` walks ``s12`` metres from point 1 along azimuth ``azi1``.

    Method: Karney's reduction to the auxiliary sphere. With reduced latitude beta, the Clairaut
    constant alpha0 and the sphere arc sigma, the distance, longitude and reduced-length
    integrals are smooth and periodic, so a 14-point Gauss-Legendre rule integrates them to
    rounding error. The inverse problem is solved for the starting azimuth with a safeguarded
    Newton iteration inside a bracket: the longitude difference is a monotonic function of the
    starting azimuth once the points are put in a canonical position (first point in the
    southern hemisphere and no closer to the equator than the second, eastward). That bracket
    makes the near-antipodal case, where Vincenty's iteration fails to converge, an ordinary
    (if slower) solve. Accuracy against Karney's published test set is a few nanometres.
    Zero-length lines return azimuth 0. Azimuths of very short lines are limited by rounding in
    the longitude difference: about 1e-7 degrees for a 0.3 m line (a lateral error of well under a
    nanometre), improving in proportion for longer ones. Distances are good to a few nanometres.
    """

    def __init__(self, ellipsoid: Ellipsoid = WGS84):
        self.ellipsoid = ellipsoid

    # -- inverse ----------------------------------------------------------------------------
    def inverse(self, lat1, lon1, lat2, lon2):
        """Return ``(s12, azi1, azi2)``: metres, and forward azimuths (degrees) at points 1 and 2."""
        args = np.broadcast_arrays(*(np.asarray(v, float) for v in (lat1, lon1, lat2, lon2)))
        if args[0].ndim == 0:
            return self._inverse_scalar(*(float(v) for v in args))
        flat = [v.ravel() for v in args]
        res = np.array([self._inverse_scalar(*vals) for vals in zip(*flat)]).reshape(-1, 3)
        shape = args[0].shape
        return res[:, 0].reshape(shape), res[:, 1].reshape(shape), res[:, 2].reshape(shape)

    def _inverse_scalar(self, lat1, lon1, lat2, lon2):
        ell = self.ellipsoid
        f, a, b = ell.f, ell.a, ell.b
        if any(math.isnan(v) for v in (lat1, lon1, lat2, lon2)):
            return math.nan, math.nan, math.nan
        if abs(lat1) > 90.0 or abs(lat2) > 90.0:
            raise ValueError("latitude must be within -90..90 degrees")
        lon12 = float(_wrap180(lon2 - lon1))
        lonsign = 1.0 if lon12 >= 0.0 else -1.0
        lon12 = abs(lon12)
        swapp = 1.0
        if abs(lat1) < abs(lat2):
            swapp = -1.0
            lonsign = -lonsign
            lat1, lat2 = lat2, lat1
        latsign = 1.0 if lat1 < 0.0 else -1.0
        lat1, lat2 = lat1 * latsign, lat2 * latsign  # now lat1 <= 0 and |lat2| <= -lat1
        if lat1 == lat2 and lon12 == 0.0:
            return 0.0, 0.0, 0.0
        sb1, cb1 = _reduced(ell, lat1)
        sb1 = -abs(sb1)  # keeps -0.0 for lat1 == 0, which puts sigma1 on the right branch
        sb2, cb2 = _reduced(ell, lat2)
        if abs(lat2) == abs(lat1):  # exact symmetry of the two reduced latitudes
            sb2 = math.copysign(sb1, sb2)
            cb2 = cb1
        lam12 = math.radians(lon12)

        def finish(s1, c1, s2, c2, s12):
            # undo the canonical frame; (s, c) are sin and cos of the azimuths
            if swapp < 0:
                s1, c1, s2, c2 = -s2, -c2, -s1, -c1
            s1, s2 = s1 * lonsign, s2 * lonsign
            c1, c2 = c1 * latsign, c2 * latsign
            return s12, math.degrees(math.atan2(s1, c1)), math.degrees(math.atan2(s2, c2))

        if lat1 == 0.0 and lat2 == 0.0 and lam12 <= math.pi * (1.0 - f):  # along the equator
            return finish(1.0, 0.0, 1.0, 0.0, a * lam12)

        ep2 = ell.ep2

        def evaluate(alp1):
            sa1, ca1 = math.sin(alp1), math.cos(alp1)
            salp0 = sa1 * cb1
            calp0 = max(math.hypot(ca1, sa1 * sb1), _TINY)
            # point 1 on the auxiliary sphere, as a (sin, cos) pair of sigma1
            ss1, cs1 = sb1, ca1 * cb1
            h = math.hypot(ss1, cs1) or 1.0
            ss1, cs1 = ss1 / h, cs1 / h
            # point 2: cos(sigma2) calp0 = c2 = cos(alpha2) cos(beta2) >= 0, written as a sum of
            # two squares (Karney 2013) because calp0^2 - sin^2(beta2) loses all its digits for
            # short or near-antipodal lines
            c2 = math.hypot(ca1 * cb1, math.sqrt(max((cb2 - cb1) * (cb2 + cb1), 0.0)))
            ss2, cs2 = sb2, c2
            h = math.hypot(ss2, cs2) or 1.0
            ss2, cs2 = ss2 / h, cs2 / h
            sig12 = math.atan2(max(cs1 * ss2 - ss1 * cs2, 0.0), cs1 * cs2 + ss1 * ss2)
            sig1 = math.atan2(ss1, cs1)
            sig2 = sig1 + sig12
            k2 = ep2 * calp0 * calp0
            i1, jj, i3 = _integrals(k2, f, sig1, sig2)
            omega12 = sig12 + _omega_minus_sigma(salp0, ss2, cs2) - _omega_minus_sigma(salp0, ss1, cs1)
            lam = omega12 - f * salp0 * i3
            return lam, (sa1, ca1, salp0, calp0, ss1, cs1, ss2, cs2, c2, k2, i1, jj)

        # spherical first guess (omega12 = lam12), then a safeguarded Newton inside [0, pi]
        alp = math.atan2(cb2 * math.sin(lam12), cb1 * sb2 - sb1 * cb2 * math.cos(lam12))
        alp = min(max(alp, 0.0), math.pi)
        lo, hi = 0.0, math.pi
        info = None
        for _ in range(100):
            lam, info = evaluate(alp)
            fval = lam - lam12
            if fval > 0.0:
                hi = alp
            else:
                lo = alp
            if fval == 0.0 or abs(fval) <= 1.0e-15 or hi - lo < 1.0e-15:
                break
            sa1, ca1, salp0, calp0, ss1, cs1, ss2, cs2, c2, k2, i1, jj = info
            new = None
            if c2 > 0.0:
                w1 = math.sqrt(1.0 + k2 * ss1 * ss1)
                w2 = math.sqrt(1.0 + k2 * ss2 * ss2)
                m12 = b * (w2 * cs1 * ss2 - w1 * ss1 * cs2 - cs1 * cs2 * jj)
                deriv = m12 / (a * c2)
                if deriv > 0.0 and math.isfinite(deriv):
                    new = alp - fval / deriv
            if new is None or not (lo < new < hi):
                new = 0.5 * (lo + hi)
            step = new - alp
            alp = new
            if abs(step) < 1.0e-15:
                lam, info = evaluate(alp)
                break
        sa1, ca1, salp0, calp0, ss1, cs1, ss2, cs2, c2, k2, i1, jj = info
        s12 = b * i1
        sa2 = salp0 / cb2
        ca2 = c2 / cb2
        h2 = math.hypot(sa2, ca2)
        return finish(sa1, ca1, sa2 / h2, ca2 / h2, s12)

    # -- direct -----------------------------------------------------------------------------
    def direct(self, lat1, lon1, azi1, s12):
        """Return ``(lat2, lon2, azi2)``: end point and forward azimuth there (degrees).

        ``s12`` may be negative (walk backwards) and may be longer than the Earth's
        circumference (the geodesic then winds around more than once).
        """
        args = np.broadcast_arrays(*(np.asarray(v, float) for v in (lat1, lon1, azi1, s12)))
        if args[0].ndim == 0:
            return self._direct_scalar(*(float(v) for v in args))
        flat = [v.ravel() for v in args]
        res = np.array([self._direct_scalar(*vals) for vals in zip(*flat)]).reshape(-1, 3)
        shape = args[0].shape
        return res[:, 0].reshape(shape), res[:, 1].reshape(shape), res[:, 2].reshape(shape)

    def _direct_scalar(self, lat1, lon1, azi1, s12):
        ell = self.ellipsoid
        f, b, ep2 = ell.f, ell.b, ell.ep2
        if any(math.isnan(v) for v in (lat1, lon1, azi1, s12)):
            return math.nan, math.nan, math.nan
        if abs(lat1) > 90.0:
            raise ValueError("latitude must be within -90..90 degrees")
        back = s12 < 0.0
        if back:  # walking backwards = walking forwards the other way, azimuth reversed again at the end
            azi1, s12 = azi1 + 180.0, -s12
        sa, ca = _sincosd(azi1)
        sgn = -1.0 if sa < 0.0 else 1.0  # mirror westward lines to eastward ones
        sa = abs(sa)
        sb1, cb1 = _reduced(ell, lat1)
        salp0 = sa * cb1
        calp0 = math.hypot(ca, sa * sb1)
        ss1, cs1 = sb1, ca * cb1
        h = math.hypot(ss1, cs1)
        if h == 0.0:  # on the equator heading exactly east or west: the line is the equator itself
            ss1, cs1 = 0.0, 1.0
        else:
            ss1, cs1 = ss1 / h, cs1 / h
        sig1 = math.atan2(ss1, cs1)
        k2 = ep2 * calp0 * calp0
        target = s12 / b
        x = target / math.sqrt(1.0 + 0.5 * k2)  # sigma12 first guess
        for _ in range(12):
            i1, _jj, _i3 = _integrals(k2, f, sig1, sig1 + x)
            ss2 = ss1 * math.cos(x) + cs1 * math.sin(x)
            dx = (i1 - target) / math.sqrt(1.0 + k2 * ss2 * ss2)
            x -= dx
            if abs(dx) <= 1.0e-16 * max(1.0, abs(x)):
                break
        sig2 = sig1 + x
        i1, _jj, i3 = _integrals(k2, f, sig1, sig2)
        ss2 = ss1 * math.cos(x) + cs1 * math.sin(x)
        cs2 = cs1 * math.cos(x) - ss1 * math.sin(x)
        sb2 = calp0 * ss2
        cb2 = math.hypot(salp0, calp0 * cs2)
        alp2 = math.atan2(salp0, calp0 * cs2)
        lam12 = x + _omega_minus_sigma(salp0, ss2, cs2) - _omega_minus_sigma(salp0, ss1, cs1) - f * salp0 * i3
        lat2 = math.degrees(math.atan2(sb2, (1.0 - f) * cb2))
        lon2 = float(_wrap180(lon1 + sgn * math.degrees(lam12)))
        azi2 = sgn * math.degrees(alp2)
        if back:
            azi2 += 180.0
        azi2 = float(_wrap180(azi2))
        return lat2, lon2, azi2

    # -- extras -----------------------------------------------------------------------------
    def distance(self, lat1, lon1, lat2, lon2):
        """Just the length of the shortest line, metres."""
        return self.inverse(lat1, lon1, lat2, lon2)[0]


# -- routes (KP) -------------------------------------------------------------------------------
class Route:
    """A latitude/longitude polyline with chainage (KP) measured along geodesic segments.

    Each leg between consecutive vertices is the shortest line on the ellipsoid (a geodesic,
    not a rhumb line and not a straight line on a map grid), so the KP is true ellipsoidal
    distance, free of the up-to-0.04 percent UTM grid scale error. ``kp_start`` (km) is the KP of
    the first vertex; ``kp_factor`` multiplies every distance (the 'KP factor' some
    packages apply); keep it 1.0 unless the project documents a factor.
    """

    def __init__(self, lat, lon, ellipsoid: Ellipsoid = WGS84, kp_start: float = 0.0, kp_factor: float = 1.0):
        lat = np.asarray(lat, dtype=float).ravel()
        lon = np.asarray(lon, dtype=float).ravel()
        if lat.size != lon.size or lat.size < 2:
            raise ValueError("a route needs at least two vertices, with equal numbers of latitudes and longitudes")
        if not (np.all(np.isfinite(lat)) and np.all(np.isfinite(lon))):
            raise ValueError("route vertices must be finite")
        if not (math.isfinite(kp_start) and math.isfinite(kp_factor) and kp_factor > 0.0):
            raise ValueError("kp_start must be finite and kp_factor positive")
        self.lat, self.lon, self.ellipsoid = lat, lon, ellipsoid
        self.kp_start, self.kp_factor = float(kp_start), float(kp_factor)
        geo = Geodesic(ellipsoid)
        s, a1, _a2 = geo.inverse(lat[:-1], lon[:-1], lat[1:], lon[1:])
        self.segment_length_m = np.asarray(s, dtype=float)
        self.segment_azimuth = np.asarray(a1, dtype=float)  # azimuth at the start of each leg
        self.cumulative_m = np.concatenate([[0.0], np.cumsum(self.segment_length_m)])

    @property
    def length_m(self) -> float:
        """Total ellipsoidal length in metres (before the KP factor)."""
        return float(self.cumulative_m[-1])

    @property
    def kp(self) -> np.ndarray:
        """KP (km) of every vertex."""
        return self.kp_start + self.kp_factor * self.cumulative_m / 1000.0

    def position_at_kp(self, kp, extrapolate: bool = False):
        """Position at ``kp`` (km): returns ``(lat, lon, azimuth)`` of the route at that point.

        The point is found by walking the exact geodesic from the start of the leg that holds
        that KP. Outside the route a ``ValueError`` is raised unless ``extrapolate`` is true,
        in which case the first or last leg is simply continued along its geodesic.
        """
        kp = np.asarray(kp, dtype=float)
        dist = (kp - self.kp_start) * 1000.0 / self.kp_factor
        total = self.cumulative_m[-1]
        tol = 1e-6
        if not extrapolate and np.any((dist < -tol) | (dist > total + tol)):
            raise ValueError(f"KP outside the route ({self.kp[0]:.6f} to {self.kp[-1]:.6f} km)")
        flat = dist.ravel()
        valid = np.flatnonzero(self.segment_length_m > 0.0)
        if valid.size == 0:
            raise ValueError("route has zero length")
        idx = np.searchsorted(self.cumulative_m, flat, side="right") - 1
        idx = np.clip(idx, 0, self.segment_length_m.size - 1)
        # a zero-length leg cannot carry a KP; move to the nearest leg with length
        bad = self.segment_length_m[idx] <= 0.0
        if bad.any():
            idx[bad] = valid[np.clip(np.searchsorted(valid, idx[bad]), 0, valid.size - 1)]
        geo = Geodesic(self.ellipsoid)
        out = np.empty((flat.size, 3))
        for k, (d, i) in enumerate(zip(flat, idx)):
            along = d - self.cumulative_m[i]
            la, lo, az2 = geo._direct_scalar(self.lat[i], self.lon[i], self.segment_azimuth[i], along)
            out[k] = (la, lo, az2)
        shape = dist.shape
        return (_out(out[:, 0].reshape(shape)), _out(out[:, 1].reshape(shape)), _out(out[:, 2].reshape(shape)))


def cumulative_distance(lat, lon, ellipsoid: Ellipsoid = WGS84) -> np.ndarray:
    """Cumulative geodesic distance in metres along a polyline, starting at 0."""
    return Route(lat, lon, ellipsoid).cumulative_m


def route_length(lat, lon, ellipsoid: Ellipsoid = WGS84) -> float:
    """Total geodesic length in metres of a latitude/longitude polyline."""
    return Route(lat, lon, ellipsoid).length_m


# ---------------------------------------------------------------------------------------------
# 5. Custom CRS container
# ---------------------------------------------------------------------------------------------
CRS_FORMAT = "sidescan.geodesy.crs"
_CRS_VERSION = 1


@dataclass(frozen=True)
class TMParams:
    """Transverse Mercator parameters of a custom projected CRS (degrees and metres)."""

    lat0: float = 0.0
    lon0: float = 0.0
    k0: float = 1.0
    fe: float = 0.0
    fn: float = 0.0

    def validate(self):
        TransverseMercator(WGS84, self.lon0, self.k0, self.fe, self.fn, self.lat0)  # reuses its checks
        if max(abs(self.fe), abs(self.fn)) > 1.0e9:
            raise ValueError("false easting/northing beyond 1e9 m is not plausible")

    def to_dict(self) -> dict:
        return {"method": "transverse_mercator", "lat0": self.lat0, "lon0": self.lon0, "k0": self.k0,
                "false_easting": self.fe, "false_northing": self.fn}

    @classmethod
    def from_dict(cls, d: dict) -> "TMParams":
        if d.get("method", "transverse_mercator") != "transverse_mercator":
            raise ValueError(f"unsupported projection method {d.get('method')!r}")
        return cls(float(d.get("lat0", 0.0)), float(d["lon0"]), float(d.get("k0", 1.0)),
                   float(d.get("false_easting", 0.0)), float(d.get("false_northing", 0.0)))


@dataclass
class CustomCRS:
    """A user-defined coordinate system: ellipsoid, optional projection, optional datum shift.

    * ``projection=None`` makes a geographic CRS (latitude/longitude on ``ellipsoid``).
    * ``datum_shift`` is a USER-SUPPLIED :class:`HelmertParams` that takes Earth-centred
      coordinates of THIS CRS's datum to WGS 84. Nothing is filled in automatically.
    * ``area_of_use`` is ``(south, west, north, east)`` in degrees, or None.

    :meth:`validate` rejects impossible values; :meth:`save` / :meth:`load` use plain JSON with
    a format tag and version. The key names (``semi_major_axis``, ``inverse_flattening``,
    ``lat0`` ...) map one-to-one onto PROJJSON, and :meth:`to_projjson` writes the PROJJSON
    form of the projected or geographic CRS (the datum shift is not exported yet; PROJJSON
    would carry it as a BoundCRS).
    """

    name: str
    ellipsoid: Ellipsoid = WGS84
    projection: Optional[TMParams] = None
    datum_name: str = ""
    datum_shift: Optional[HelmertParams] = None
    datum_shift_source: str = ""
    area_of_use: Optional[Tuple[float, float, float, float]] = None
    remarks: str = ""

    @classmethod
    def utm(cls, zone: int, north: bool = True, ellipsoid: Ellipsoid = WGS84, name: Optional[str] = None) -> "CustomCRS":
        """UTM zone as a CustomCRS (name like 'WGS 84 / UTM zone 48N' when on WGS 84)."""
        p = utm_projection(zone, north, ellipsoid)
        nm = name or f"{ellipsoid.name} / UTM zone {zone}{'N' if north else 'S'}"
        return cls(nm, ellipsoid, TMParams(0.0, p.lon0, p.k0, p.fe, p.fn))

    # -- checks -----------------------------------------------------------------------------
    def validate(self) -> "CustomCRS":
        """Raise ``ValueError`` on impossible values; returns self so calls can be chained."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("CRS needs a non-empty name")
        if self.projection is not None:
            self.projection.validate()
        if self.area_of_use is not None:
            if len(self.area_of_use) != 4:
                raise ValueError("area_of_use must be (south, west, north, east)")
            s, w, n, e = (float(v) for v in self.area_of_use)
            if not (-90 <= s <= n <= 90):
                raise ValueError("area_of_use: need -90 <= south <= north <= 90")
            if not (-180 <= w <= 180 and -180 <= e <= 180):
                raise ValueError("area_of_use: longitudes must be within -180..180")
        # constructing HelmertParams already validated its numbers; re-check if it was mutated
        if self.datum_shift is not None:
            HelmertParams.from_dict(self.datum_shift.to_dict())
        return self

    def warnings(self) -> List[str]:
        """Soft warnings (legal but suspicious values)."""
        w = []
        if self.datum_shift is not None:
            w.extend(self.datum_shift.warnings())
            if not self.datum_shift_source.strip():
                w.append("datum shift has no source document recorded; official parameters must come from the "
                         "authority (e.g. JUPEM) and be cited")
        if self.projection is not None and self.area_of_use is not None:
            w_, e_ = self.area_of_use[1], self.area_of_use[3]
            if max(abs(float(_wrap180(w_ - self.projection.lon0))), abs(float(_wrap180(e_ - self.projection.lon0)))) > 15.0:
                w.append("area of use extends more than 15 degrees from the central meridian; scale error grows quickly")
        return w

    # -- projection helpers -----------------------------------------------------------------
    def projector(self) -> TransverseMercator:
        """The :class:`TransverseMercator` for this CRS (raises if it is a geographic CRS)."""
        if self.projection is None:
            raise ValueError("geographic CRS has no projection")
        p = self.projection
        return TransverseMercator(self.ellipsoid, p.lon0, p.k0, p.fe, p.fn, p.lat0)

    def forward(self, lat, lon):
        """Latitude/longitude on this CRS's datum -> grid ``(E, N)``."""
        return self.projector().forward(lat, lon)

    def inverse(self, E, N):
        """Grid ``(E, N)`` -> latitude/longitude on this CRS's datum."""
        return self.projector().inverse(E, N)

    def to_wgs84(self, lat, lon, h=0.0):
        """Geographic position on this datum -> WGS 84 using the user-supplied datum shift."""
        if self.datum_shift is None:
            raise ValueError("no datum shift defined; enter the official parameters first")
        return transform_geodetic(lat, lon, h, self.ellipsoid, WGS84, self.datum_shift)

    def from_wgs84(self, lat, lon, h=0.0):
        """WGS 84 geographic position -> this datum (exact inverse of the datum shift)."""
        if self.datum_shift is None:
            raise ValueError("no datum shift defined; enter the official parameters first")
        x, y, z = geodetic_to_ecef(lat, lon, h, WGS84)
        x, y, z = self.datum_shift.apply_inverse(x, y, z)
        return ecef_to_geodetic(x, y, z, self.ellipsoid)

    # -- (de)serialisation ------------------------------------------------------------------
    def to_dict(self) -> dict:
        self.validate()
        d = {"format": CRS_FORMAT, "version": _CRS_VERSION, "name": self.name, "ellipsoid": self.ellipsoid.to_dict()}
        if self.datum_name:
            d["datum_name"] = self.datum_name
        if self.projection is not None:
            d["projection"] = self.projection.to_dict()
        if self.datum_shift is not None:
            d["datum_shift_to_wgs84"] = self.datum_shift.to_dict()
            d["datum_shift_source"] = self.datum_shift_source
        if self.area_of_use is not None:
            d["area_of_use"] = [float(v) for v in self.area_of_use]
        if self.remarks:
            d["remarks"] = self.remarks
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CustomCRS":
        if d.get("format") != CRS_FORMAT:
            raise ValueError(f"not a {CRS_FORMAT} definition")
        if int(d.get("version", 0)) != _CRS_VERSION:
            raise ValueError(f"unsupported CRS definition version {d.get('version')!r}")
        crs = cls(
            name=str(d["name"]),
            ellipsoid=Ellipsoid.from_dict(d["ellipsoid"]),
            projection=TMParams.from_dict(d["projection"]) if d.get("projection") else None,
            datum_name=str(d.get("datum_name", "")),
            datum_shift=HelmertParams.from_dict(d["datum_shift_to_wgs84"]) if d.get("datum_shift_to_wgs84") else None,
            datum_shift_source=str(d.get("datum_shift_source", "")),
            area_of_use=tuple(float(v) for v in d["area_of_use"]) if d.get("area_of_use") else None,
            remarks=str(d.get("remarks", "")),
        )
        return crs.validate()

    def save(self, path) -> None:
        """Write the definition as indented JSON."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
            fh.write("\n")

    @classmethod
    def load(cls, path) -> "CustomCRS":
        """Read and validate a definition written by :meth:`save`."""
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def to_projjson(self) -> dict:
        """PROJJSON for this CRS (ProjectedCRS, or GeographicCRS when there is no projection).

        The layout follows the PROJ documentation's EPSG:32631 example (read while writing this).
        EPSG parameter codes 8801, 8802, 8805, 8806, 8807 and method code 9807 are taken from
        that same example. It has not been loaded into PROJ here (pyproj is unavailable), so
        treat it as unvalidated against the official JSON schema.
        """
        self.validate()
        ell = self.ellipsoid
        ell_json = {"name": ell.name}
        if math.isinf(ell.inv_f):
            ell_json["radius"] = ell.a
        else:
            ell_json["semi_major_axis"] = ell.a
            ell_json["inverse_flattening"] = ell.inv_f
        geographic = {
            "type": "GeographicCRS",
            "name": self.datum_name or self.name,
            "datum": {"type": "GeodeticReferenceFrame", "name": self.datum_name or self.name, "ellipsoid": ell_json},
            "coordinate_system": {"subtype": "ellipsoidal", "axis": [
                {"name": "Geodetic latitude", "abbreviation": "Lat", "direction": "north", "unit": "degree"},
                {"name": "Geodetic longitude", "abbreviation": "Lon", "direction": "east", "unit": "degree"}]},
        }
        if self.projection is None:
            geographic["name"] = self.name
            return geographic
        p = self.projection

        def par(nm, val, unit, code):
            return {"name": nm, "value": val, "unit": unit, "id": {"authority": "EPSG", "code": code}}

        return {
            "type": "ProjectedCRS",
            "name": self.name,
            "base_crs": geographic,
            "conversion": {
                "name": self.name,
                "method": {"name": "Transverse Mercator", "id": {"authority": "EPSG", "code": 9807}},
                "parameters": [
                    par("Latitude of natural origin", p.lat0, "degree", 8801),
                    par("Longitude of natural origin", p.lon0, "degree", 8802),
                    par("Scale factor at natural origin", p.k0, "unity", 8805),
                    par("False easting", p.fe, "metre", 8806),
                    par("False northing", p.fn, "metre", 8807),
                ],
            },
            "coordinate_system": {"subtype": "Cartesian", "axis": [
                {"name": "Easting", "abbreviation": "E", "direction": "east", "unit": "metre"},
                {"name": "Northing", "abbreviation": "N", "direction": "north", "unit": "metre"}]},
        }
