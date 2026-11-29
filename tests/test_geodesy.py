"""Tests for sidescan.geodesy.

Evidence labels used in the docstrings:
  [PUBLISHED]  compared with a worked example or table read from a published source while this
               module was written (EPSG Guidance Note 7-2 pages, Geoscience Australia GDA manual,
               Karney's GeographicLib test set, PROJ's PROJJSON page).
  [INDEPENDENT] checked against separate maths (elliptic integrals, finite differences,
               a Vincenty implementation written here, a numerical Fourier analysis).
  [ROUNDTRIP]  only proves forward and inverse agree with each other.
pyproj / geographiclib are used only if importable, otherwise those tests skip.
"""
import json
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ellipe, ellipeinc

from sidescan import geo, geodesy as g

dms = lambda d, m, s: d + m / 60.0 + s / 3600.0  # noqa: E731


# =============================================================================================
# 1. Ellipsoids
# =============================================================================================
def test_ellipsoid_constants_as_read_from_registry():
    """[PUBLISHED] a and 1/f exactly as shown on the EPSG registry mirror (epsg.io)."""
    table = {
        "WGS 84": (6378137.0, 298.257223563, 7030),
        "GRS 1980": (6378137.0, 298.257222101, 7019),
        "WGS 72": (6378135.0, 298.26, 7043),
        "Airy 1830": (6377563.396, 299.3249646, 7001),
        "Clarke 1880 (RGS)": (6378249.145, 293.465, 7012),
        "Everest 1830 Modified": (6377304.063, 300.8017, 7018),
        "Everest 1830 (1967 Definition)": (6377298.556, 300.8017, 7016),
        "Everest 1830 (RSO 1969)": (6377295.664, 300.8017, 7056),
    }
    for name, (a, invf, code) in table.items():
        e = g.get_ellipsoid(name)
        assert (e.a, e.inv_f, e.epsg_code) == (a, invf, code)
        assert g.get_ellipsoid(code) is e


def test_ellipsoid_derived_values():
    e = g.WGS84
    assert e.b == pytest.approx(6356752.314245, abs=1e-5)  # well-known WGS 84 derived value
    assert e.e2 == pytest.approx(0.00669437999014, abs=1e-14)
    assert e.n == pytest.approx((e.a - e.b) / (e.a + e.b), rel=1e-14)
    assert e.ep2 == pytest.approx((e.a ** 2 - e.b ** 2) / e.b ** 2, rel=1e-12)
    s = g.Ellipsoid("sphere", 6371000.0)
    assert s.f == 0 and s.b == s.a and s.rectifying_radius == pytest.approx(6371000.0)
    assert g.Ellipsoid.from_axes("x", 6378137.0, e.b).inv_f == pytest.approx(e.inv_f, rel=1e-9)


@pytest.mark.parametrize("kwargs", [
    dict(a=0.0, inv_f=298.0), dict(a=-1.0, inv_f=298.0), dict(a=float("nan"), inv_f=298.0),
    dict(a=float("inf"), inv_f=298.0), dict(a=6378137.0, inv_f=1.0), dict(a=6378137.0, inv_f=50.0),
    dict(a=6378137.0, inv_f=-298.0), dict(a=6378137.0, inv_f=float("nan")),
])
def test_ellipsoid_rejects_impossible_values(kwargs):
    with pytest.raises(ValueError):
        g.Ellipsoid("bad", **kwargs)


def test_unknown_ellipsoid_lookup():
    with pytest.raises(KeyError):
        g.get_ellipsoid("Bessel 1841 (not registered)")


def test_meridian_arc_matches_direct_quadrature():
    """[INDEPENDENT] M(phi) = a(1-e2) * integral (1-e2 sin^2)^-1.5, by scipy quad; no elliptic functions."""
    e = g.WGS84
    for lat in (0.0, 1.0, 3.14, 45.0, 84.0, -30.0, 90.0):
        ref, _ = quad(lambda t: (1 - e.e2 * math.sin(t) ** 2) ** -1.5, 0.0, math.radians(lat), epsabs=1e-12, epsrel=1e-12)
        ref *= e.a * (1 - e.e2)
        assert e.meridian_arc(lat) == pytest.approx(ref, abs=1e-6)
    # about 110574.389 m for the first degree on WGS 84, 10001965.729 m pole to equator
    assert e.meridian_arc(1.0) == pytest.approx(110574.389, abs=2e-3)
    assert e.meridian_arc(90.0) == pytest.approx(10001965.729, abs=2e-3)


def test_meridian_arc_inverse_and_rectifying_radius_series():
    e = g.WGS84
    lats = np.linspace(-89.0, 89.0, 41)
    assert np.allclose(e.latitude_from_meridian_arc(e.meridian_arc(lats)), lats, atol=1e-11)
    n = e.n  # Karney (2011) Eq. 29, as read from the paper
    series = e.a / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64 + n ** 6 / 256)
    assert e.rectifying_radius == pytest.approx(series, rel=1e-15)
    assert e.rectifying_latitude(90.0) == pytest.approx(math.pi / 2, abs=1e-15)


def test_ellipsoid_dict_roundtrip_uses_projjson_names():
    d = g.EVEREST_1830_MODIFIED.to_dict()
    assert d["semi_major_axis"] == 6377304.063 and d["inverse_flattening"] == 300.8017
    assert g.Ellipsoid.from_dict(d) == g.EVEREST_1830_MODIFIED
    sph = g.Ellipsoid("sphere", 6371000.0)
    assert sph.to_dict()["radius"] == 6371000.0 and g.Ellipsoid.from_dict(sph.to_dict()) == sph
    with pytest.raises(ValueError):
        g.Ellipsoid.from_dict({"name": "x", "semi_major_axis": 6378137.0})


# =============================================================================================
# 2. Transverse Mercator
# =============================================================================================
def _osgb():
    # EPSG GN 7-2 worked example parameters (Airy 1830, OSGB36 / British National Grid)
    return g.TransverseMercator(g.AIRY_1830, lon0=-2.0, k0=0.9996013, fe=400000.0, fn=-100000.0, lat0=49.0)


def test_epsg_guidance_note_tm_example():
    """[PUBLISHED] EPSG TM method 9807 page: 50 30 00 N, 00 30 00 E -> E 577274.99, N 69740.50."""
    p = _osgb()
    E, N = p.forward(dms(50, 30, 0), 0.5)
    assert E == pytest.approx(577274.99, abs=0.005) and N == pytest.approx(69740.50, abs=0.005)
    lat, lon = p.inverse(577274.99, 69740.50)  # inputs are rounded to 1 cm, so ~3 mm of slack
    assert lat == pytest.approx(50.5, abs=1e-7) and lon == pytest.approx(0.5, abs=1e-7)
    # the page's intermediate constant: M0 = 5429228.602 m for the 49N origin
    assert p._A * p._mu0 == pytest.approx(5429228.602, abs=0.0015)
    # origin maps to the false origin exactly
    assert p.forward(49.0, -2.0) == pytest.approx((400000.0, -100000.0), abs=1e-6)


def test_geoscience_australia_flinders_peak():
    """[PUBLISHED] GDA technical manual v2.4, Flinders Peak, GRS80, MGA zone 55 (millimetres)."""
    p = g.utm_projection(55, False, g.GRS80)
    lat, lon = -dms(37, 57, 3.7203), dms(144, 25, 29.5244)
    E, N, gamma, k = p.forward_full(lat, lon)
    assert E == pytest.approx(273741.297, abs=0.001)
    assert N == pytest.approx(5796489.777, abs=0.001)
    assert k == pytest.approx(1.00023056, abs=1e-8)
    # GA prints -01 35 03.65 with the opposite sign convention to EPSG/GeographicLib
    assert -gamma == pytest.approx(-dms(1, 35, 3.65), abs=0.01 / 3600)
    la, lo = p.inverse(273741.297, 5796489.777)
    assert la == pytest.approx(lat, abs=2e-8) and lo == pytest.approx(lon, abs=2e-8)


def test_wikipedia_cn_tower_example_to_the_metre():
    """[PUBLISHED, low precision] Wikipedia UTM article: 43 38 33.24 N, 79 23 13.7 W -> 17N 630084 4833438."""
    E, N = g.utm_projection(17, True).forward(dms(43, 38, 33.24), -dms(79, 23, 13.7))
    assert abs(E - 630084) < 1.0 and abs(N - 4833438) < 1.0


def test_published_epsg_h_constants_for_airy():
    """[PUBLISHED] GN 7-2 prints h1..h4 = alpha_1..4 for the Airy example (n = 0.00167322). Those are the
    polynomials cut off at n^4; ours run to n^6, so compare against the n^4 cut-off of our own table."""
    n = g.AIRY_1830.n
    assert n == pytest.approx(0.00167322, abs=1e-8)
    cut = [sum(c * n ** p for c, p in terms if p <= 4) for terms in g._ALPHA_TERMS[:4]]
    full, _ = g._kruger_alpha_beta(n)
    # tolerance = half a unit in the last printed digit
    for got, want, tol in zip(cut, (0.0008347452, 0.0000007554, 1.18487e-09, 2.40864e-12), (5e-11, 5e-11, 5e-15, 5e-18)):
        assert got == pytest.approx(want, abs=tol)
    for a, b in zip(full[:4], cut):
        assert abs(a - b) < 2e-14  # the extra n^5, n^6 terms are tiny for this ellipsoid
    assert g.AIRY_1830.rectifying_radius == pytest.approx(6366914.609, abs=0.0015)  # 'B' in the example


def _fourier_coefficients(e2, order=6, m=96):
    """Kruger alpha_j, beta_j by numerical Fourier analysis of mu(chi) and chi(mu): no tables."""
    e = math.sqrt(e2)

    def chi(phi):
        s = np.sin(phi)
        return np.arctan(np.sinh(np.arctanh(s) - e * np.arctanh(e * s)))

    def mu(phi):
        s, c = np.sin(phi), np.cos(phi)
        return 0.5 * np.pi * (ellipeinc(phi, e2) - e2 * s * c / np.sqrt(1 - e2 * s * s)) / ellipe(e2)

    def bisect(fn, target):
        lo, hi = np.full_like(target, -np.pi / 2), np.full_like(target, np.pi / 2)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            up = fn(mid) < target
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return 0.5 * (lo + hi)

    x = -np.pi / 2 + (np.arange(m) + 0.5) * np.pi / m
    phi = bisect(chi, x)
    alpha = [(2 / m) * np.sum((mu(phi) - x) * np.sin(2 * j * x)) for j in range(1, order + 1)]
    phi2 = bisect(mu, x)
    beta = [-(2 / m) * np.sum((chi(phi2) - x) * np.sin(2 * j * x)) for j in range(1, order + 1)]
    return np.array(alpha), np.array(beta)


@pytest.mark.parametrize("inv_f", [25.0, 50.0])
def test_kruger_tables_agree_with_numerical_fourier_analysis(inv_f):
    """[INDEPENDENT] The printed alpha/beta (through n^6) differ from the exact Fourier coefficients only
    at order n^7. At large n that residual is visible and scales as n^7; a wrong digit in any term up to
    n^6 (such as the 179/178 misprint for 179/168) would show up as a residual of order n^5 or n^6."""
    f = 1.0 / inv_f
    n = f / (2 - f)
    fa, fb = _fourier_coefficients(f * (2 - f))
    ta, tb = g._kruger_alpha_beta(n)
    assert np.all(np.abs((fa - ta) / n ** 7) < 5.0)
    assert np.all(np.abs((fb - tb) / n ** 7) < 5.0)


def test_kruger_forward_derivative_identity():
    """[INDEPENDENT] At the equator on the central meridian the scale must be exactly k0:
    A * (1 + sum 2 j alpha_j) = a."""
    e = g.WGS84
    alpha, _ = g._kruger_alpha_beta(e.n)
    assert e.rectifying_radius * (1 + sum(2 * (j + 1) * a for j, a in enumerate(alpha))) == pytest.approx(e.a, abs=1e-8)


def test_central_meridian_is_scaled_meridian_arc():
    """[INDEPENDENT] On the central meridian E = FE and N = FN + k0 * (meridian arc from the origin latitude)."""
    p = g.TransverseMercator(g.WGS84, 105.0, 0.9996, 500000.0, 0.0, 0.0)
    for lat in (0.0, 1.5, 12.3, 45.0, -33.0, 80.0):
        E, N = p.forward(lat, 105.0)
        assert E == pytest.approx(500000.0, abs=1e-8)
        assert N == pytest.approx(0.9996 * g.WGS84.meridian_arc(lat), abs=1e-6)
    q = g.TransverseMercator(g.WGS84, 105.0, 0.9996, 500000.0, 10.0, 3.0)  # non-zero origin latitude
    E, N = q.forward(20.0, 105.0)
    assert N == pytest.approx(10.0 + 0.9996 * (g.WGS84.meridian_arc(20.0) - g.WGS84.meridian_arc(3.0)), abs=1e-6)


def test_known_closed_forms_at_equator():
    """[INDEPENDENT] On the equator the arc to the central meridian is a * dlon only to first order, but
    the point k0*A*atanh(sin dlon) is exact for a sphere: check the sphere limit."""
    sph = g.Ellipsoid("sphere", 6371000.0)
    p = g.TransverseMercator(sph, 0.0, 1.0, 0.0, 0.0, 0.0)
    for dl in (1.0, 10.0, 40.0):
        E, N = p.forward(0.0, dl)
        assert E == pytest.approx(6371000.0 * math.atanh(math.sin(math.radians(dl))), abs=1e-6)
        assert N == pytest.approx(0.0, abs=1e-6)
    # sphere, general point: Snyder's spherical TM, x = R atanh(cos(phi) sin(dl)), y = R atan2(tan(phi), cos(dl))
    E, N = p.forward(45.0, 20.0)
    assert E == pytest.approx(6371000.0 * math.atanh(math.cos(math.radians(45)) * math.sin(math.radians(20))), abs=1e-6)
    assert N == pytest.approx(6371000.0 * math.atan2(math.tan(math.radians(45)), math.cos(math.radians(20))), abs=1e-6)


@pytest.mark.parametrize("lat,lon", [(3.0, 102.5), (-34.0, 143.0), (60.0, 5.0), (1.2, 98.0), (-5.0, 100.4)])
def test_scale_convergence_conformality_by_finite_differences(lat, lon):
    """[INDEPENDENT] Central differences of the forward map give the local scale (against the exact
    meridian arc and parallel radius), orthogonality of the grid, and the grid bearing of true north."""
    p = g.utm_projection(int(g.utm_zone(lat, lon, use_exceptions=False)), lat >= 0)
    e = g.WGS84
    h = 1e-4
    E, N, gam, k = p.forward_full(lat, lon)
    Ep, Np = p.forward(lat + h, lon)
    Em, Nm = p.forward(lat - h, lon)
    El, Nl = p.forward(lat, lon + h)
    Eo, No = p.forward(lat, lon - h)
    dphi = np.array([Ep - Em, Np - Nm])
    dlam = np.array([El - Eo, Nl - No])
    arc = e.meridian_arc(lat + h) - e.meridian_arc(lat - h)
    nu = e.a / math.sqrt(1 - e.e2 * math.sin(math.radians(lat)) ** 2)
    par = nu * math.cos(math.radians(lat)) * math.radians(2 * h)
    assert np.hypot(*dphi) / arc == pytest.approx(k, rel=1e-8)
    assert np.hypot(*dlam) / par == pytest.approx(k, rel=1e-8)
    assert abs(dphi @ dlam) / (np.hypot(*dphi) * np.hypot(*dlam)) < 1e-7  # conformal: meridian and parallel stay perpendicular
    grid_bearing_of_true_north = math.degrees(math.atan2(dphi[0], dphi[1]))
    assert -gam == pytest.approx(grid_bearing_of_true_north, abs=1e-6)  # true azimuth = grid bearing + gamma
    # sign: east of the central meridian in the north (or west in the south) gives positive convergence
    assert (gam > 0) == ((lon - p.lon0) * lat > 0)


@pytest.mark.parametrize("zone", [46, 47, 48, 49, 50, 51])
@pytest.mark.parametrize("north", [True, False])
def test_utm_roundtrip_all_requested_zones_and_edges(zone, north):
    """[ROUNDTRIP] Zones 46-51, both hemispheres, random points plus the zone edges, equator, 84N and 80S."""
    p = g.utm_projection(zone, north)
    cm = p.lon0
    rng = np.random.default_rng(zone * 2 + north)
    lat = np.concatenate([rng.uniform(-80, 84, 600), [0.0, 0.0, 0.0, 1e-9, -1e-9, 84.0, 84.0, -80.0, -80.0, 0.0]])
    lon = np.concatenate([cm + rng.uniform(-3.2, 3.2, 600),
                          [cm, cm + 3.0, cm - 3.0, cm + 3.0, cm - 3.0, cm + 3.0, cm - 3.0, cm + 3.0, cm - 3.0, cm + 3.5]])
    E, N = p.forward(lat, lon)
    la, lo = p.inverse(E, N)
    err = np.hypot((la - lat) * 111200.0, (lo - lon) * 111200.0 * np.cos(np.radians(lat)))
    assert err.max() < 1e-6
    # equator points sit on N = 0 (north zones) or 1e7 (south zones), central meridian on E = 500000
    E0, N0 = p.forward(0.0, cm)
    assert (E0, N0) == pytest.approx((500000.0, 0.0 if north else 1e7), abs=1e-8)


def test_equator_zone_edge_values():
    """[INDEPENDENT] At lat 0, dlon = 3 deg the easting is k0*a*atanh-like; check against the ellipsoid
    series by round trip to a different zone (47 vs 48 use different meridians, same ground point)."""
    # the point 102E on the equator, seen from zone 47 (CM 99) and zone 48 (CM 105)
    E47, N47 = g.utm_projection(47).forward(0.0, 102.0)
    E48, N48 = g.utm_projection(48).forward(0.0, 102.0)
    assert N47 == pytest.approx(0.0, abs=1e-8) and N48 == pytest.approx(0.0, abs=1e-8)
    assert E47 - 500000.0 == pytest.approx(-(E48 - 500000.0), abs=1e-6)  # symmetric about the zone boundary


def test_series_converges_across_wide_longitude():
    """[ROUNDTRIP] Round trip stays within about 10 micrometres out to 59 degrees; refuse beyond 60."""
    p = g.TransverseMercator(g.WGS84, 0.0, 1.0, 0.0, 0.0, 0.0)
    for dl in (10.0, 35.0, 59.0):
        for lat in (-70.0, 0.0, 45.0):
            E, N = p.forward(lat, dl)
            la, lo = p.inverse(E, N)
            tol = 1e-6 if dl < 40 else 2e-5
            assert (la - lat) * 111000 == pytest.approx(0.0, abs=tol)
            assert (lo - dl) * 111000 * math.cos(math.radians(lat)) == pytest.approx(0.0, abs=tol)
    with pytest.raises(ValueError):
        p.forward(10.0, 61.0)
    with pytest.raises(ValueError):
        p.inverse(1.0e7, 0.0)


def test_poles_and_nan():
    p = g.utm_projection(31)
    E, N, gam, k = p.forward_full(90.0, 3.0)
    assert E == pytest.approx(500000.0, abs=1e-6) and N == pytest.approx(0.9996 * g.WGS84.meridian_arc(90.0), abs=1e-5)
    assert math.isnan(gam) and math.isnan(k)
    assert all(math.isnan(v) for v in p.forward(np.nan, 3.0))


def test_array_shapes_and_scalar_types():
    p = g.utm_projection(48)
    lat = np.array([[1.0, 2.0], [3.0, 4.0]])
    E, N = p.forward(lat, 105.5)
    assert E.shape == (2, 2) and N.shape == (2, 2)
    E0, N0 = p.forward(1.0, 105.5)
    assert isinstance(E0, float) and E0 == E[0, 0]
    la, lo = p.inverse(E, N)
    assert la.shape == (2, 2) and np.allclose(la, lat, atol=1e-12)


def test_matches_existing_geo_module_within_a_micrometre_in_zone():
    """geo.py uses the same Kruger series but only to n^4 and a 4-term inverse; inside a zone the two agree
    to well under a micrometre (forward) and a few micrometres (inverse). They DIFFER in that geo.py
    has no zone exceptions, no ellipsoid choice, no convergence/scale and no range check."""
    rng = np.random.default_rng(3)
    lat = rng.uniform(-80, 84, 3000)
    lon = 105.0 + rng.uniform(-3, 3, 3000)
    E1, N1, _z, _n = geo.latlon_to_utm(lat, lon, zone=48, north=True)
    E2, N2 = g.utm_projection(48, True).forward(lat, lon)
    assert np.abs(E1 - E2).max() < 1e-6 and np.abs(N1 - N2).max() < 1e-6
    la1, lo1 = geo.utm_to_latlon(E1, N1, 48, True)
    la2, lo2 = g.utm_to_latlon(E1, N1, 48, True)
    assert np.abs(la1 - la2).max() * 111200 < 2e-5 and np.abs(lo1 - lo2).max() * 111200 < 2e-5
    # the new call shape is a drop-in for geo.latlon_to_utm
    a = geo.latlon_to_utm(lat[:50], lon[:50])
    b = g.latlon_to_utm(lat[:50], lon[:50])
    assert a[2:] == b[2:] and np.allclose(a[0], b[0], atol=1e-6) and np.allclose(a[1], b[1], atol=1e-6)
    assert geo.utm_epsg(48, True) == g.utm_epsg(48, True) == 32648
    assert geo.utm_zone(103.0) == g.utm_zone(2.0, 103.0) == 48
    # difference 1: Norway exception
    assert geo.utm_zone(5.0) == 31 and g.utm_zone(60.0, 5.0) == 32


def test_research_note_golden_values_confirmed():
    """The earlier research note's UTM values were computed without pyproj and flagged UNCONFIRMED.
    [INDEPENDENT] This implementation reproduces them to the millimetre (two separate code paths agree);
    still not confirmed by PROJ itself."""
    golden = [
        (3.1390, 101.6869, 47, 798648.666, 347340.964),
        (2.9213, 101.6559, 47, 795259.603, 323243.183),
        (3.8077, 103.3260, 48, 314107.767, 421051.849),
        (1.5535, 110.3593, 49, 428730.667, 171719.652),
        (5.9804, 116.0735, 50, 397456.711, 661124.328),
    ]
    for lat, lon, zone, E, N in golden:
        assert g.utm_projection(zone).forward(lat, lon) == pytest.approx((E, N), abs=0.0006)
    assert g.utm_projection(47).forward(1.0, 99.0)[1] == pytest.approx(110530.159, abs=0.0006)


def test_tm_parameter_validation():
    bad = [dict(lon0=181.0), dict(lon0=float("nan")), dict(k0=0.0), dict(k0=-1.0), dict(k0=3.0),
           dict(lat0=91.0), dict(fe=float("inf")), dict(fn=float("nan"))]
    for kw in bad:
        with pytest.raises(ValueError):
            g.TransverseMercator(g.WGS84, **kw)
    with pytest.raises(ValueError):
        g.utm_projection(0)
    with pytest.raises(ValueError):
        g.utm_projection(61)


# -- UTM zone helpers ---------------------------------------------------------------------------
def test_utm_zone_numbers_and_malaysia():
    assert g.utm_zone(0.0, -180.0) == 1 and g.utm_zone(0.0, 179.999) == 60 and g.utm_zone(0.0, 180.0) == 1
    assert g.utm_zone(0.0, -0.001) == 30 and g.utm_zone(0.0, 0.0) == 31
    assert g.utm_zone(2.9213, 101.6559) == 47      # Cyberjaya
    assert g.utm_zone(3.8077, 103.3260) == 48      # Kuantan
    assert g.utm_zone(1.5535, 110.3593) == 49      # Kuching
    assert g.utm_zone(5.9804, 116.0735) == 50      # Kota Kinabalu
    assert [g.utm_central_meridian(z) for z in (47, 48, 49, 50)] == [99.0, 105.0, 111.0, 117.0]
    assert [g.utm_epsg(z) for z in (47, 48, 49, 50)] == [32647, 32648, 32649, 32650]
    assert g.utm_epsg(48, False) == 32748
    z = g.utm_zone(np.array([1.0, 1.0]), np.array([101.0, 106.0]))
    assert list(z) == [47, 48]


def test_utm_zone_exceptions_norway_svalbard():
    assert g.utm_zone(60.0, 5.0) == 32 and g.utm_zone(60.0, 2.9) == 31 and g.utm_zone(60.0, 12.0) == 33
    assert g.utm_zone(56.0, 3.0) == 32 and g.utm_zone(55.99, 5.0) == 31 and g.utm_zone(63.99, 5.0) == 32
    assert g.utm_zone(64.0, 5.0) == 31  # above 64N the normal zone returns
    assert g.utm_zone(60.0, 5.0, use_exceptions=False) == 31
    for lon, zone in ((0.0, 31), (8.99, 31), (9.0, 33), (20.99, 33), (21.0, 35), (32.99, 35), (33.0, 37), (41.99, 37)):
        assert g.utm_zone(78.0, lon) == zone
    assert g.utm_zone(71.9, 15.0) == 33 and g.utm_zone(71.9, 5.0) == 31  # below 72N nothing changes (and 71.9/15 is 33 anyway)
    assert g.utm_zone(71.9, 25.0) == 35 and g.utm_zone(71.9, 22.0) == 34  # 34 exists below Svalbard
    assert g.utm_zone(78.0, 22.0) == 35  # zone 34 is not used above 72N


def test_utm_latitude_band_and_limits():
    assert g.utm_latitude_band(2.9) == "N" and g.utm_latitude_band(-80.0) == "C" and g.utm_latitude_band(84.0) == "X"
    assert g.utm_latitude_band(-0.1) == "M" and g.utm_latitude_band(72.0) == "X" and g.utm_latitude_band(71.99) == "W"
    with pytest.raises(ValueError):
        g.utm_latitude_band(85.0)


def test_zone_spanned_and_default_zone_pick():
    lat = np.array([3.0, 3.1, 3.2])
    lon = np.array([101.9, 102.1, 102.3])  # crosses the 47/48 boundary at 102E
    assert g.utm_zones_spanned(lat, lon) == [47, 48]
    E, N, z, north = g.latlon_to_utm(lat, lon)
    assert (z, north) == (48, True)  # median longitude is 102.1
    E2, N2, z2, _ = g.latlon_to_utm(lat, lon, zone=47)
    assert z2 == 47 and np.all(E2 > E)
    la, lo = g.utm_to_latlon(E2, N2, 47, True)
    assert np.allclose(la, lat, atol=1e-10) and np.allclose(lo, lon, atol=1e-10)


# =============================================================================================
# 3. ECEF and Helmert
# =============================================================================================
def test_ecef_epsg_example_and_known_points():
    """[PUBLISHED] EPSG method 9602 page: WGS 84, 53 48 33.82 N, 02 07 46.38 E, 73.00 m."""
    X = g.geodetic_to_ecef(dms(53, 48, 33.82), dms(2, 7, 46.38), 73.0)
    assert X == pytest.approx((3771793.97, 140253.34, 5124304.35), abs=0.005)
    assert g.geodetic_to_ecef(0.0, 0.0, 0.0) == pytest.approx((6378137.0, 0.0, 0.0), abs=1e-9)
    assert g.geodetic_to_ecef(0.0, 90.0, 10.0)[1] == pytest.approx(6378147.0, abs=1e-9)
    assert g.geodetic_to_ecef(90.0, 0.0, 0.0)[2] == pytest.approx(g.WGS84.b, abs=1e-9)
    lat, lon, h = g.ecef_to_geodetic(*X)
    assert (lat, lon, h) == pytest.approx((dms(53, 48, 33.82), dms(2, 7, 46.38), 73.0), abs=1e-8)


def test_ecef_roundtrip_including_poles_and_deep_water():
    rng = np.random.default_rng(0)
    lat = np.concatenate([rng.uniform(-90, 90, 3000), [90.0, -90.0, 0.0]])
    lon = np.concatenate([rng.uniform(-180, 180, 3000), [0.0, 0.0, 180.0]])
    h = np.concatenate([rng.uniform(-11000, 9000, 3000), [0.0, -4000.0, 0.0]])
    for ell in (g.WGS84, g.EVEREST_1830_MODIFIED):
        la, lo, hh = g.ecef_to_geodetic(*g.geodetic_to_ecef(lat, lon, h, ell), ell)
        assert np.abs(la - lat).max() * 111e3 < 1e-6 and np.abs(hh - h).max() < 1e-6
        assert np.abs(_w(lo - lon)[:-3]).max() < 1e-10


def _w(x):
    return (np.asarray(x) + 180) % 360 - 180


def _close(got, want, tol):
    """Element-wise absolute tolerance for short tuples."""
    for gv, wv, tv in zip(got, want, tol):
        assert abs(gv - wv) <= tv, (got, want, tol)


def test_helmert_epsg_published_example_wgs72_to_wgs84():
    """[PUBLISHED] EPSG method 9606 page, WGS 72 -> WGS 84 at 55N 4E h=0: tz 4.5 m, rz 0.554 arcsec, 0.219 ppm."""
    xs = g.geodetic_to_ecef(55.0, 4.0, 0.0, g.WGS72)
    assert xs == pytest.approx((3657660.66, 255768.55, 5201382.11), abs=0.005)
    pv = g.HelmertParams(0, 0, 4.5, 0, 0, 0.554, 0.219, "position_vector")
    xt = pv.apply(*xs)
    assert xt == pytest.approx((3657660.78, 255778.43, 5201387.75), abs=0.005)
    lat, lon, h = g.ecef_to_geodetic(*xt, g.WGS84)
    assert (lat - 55.0) * 3600 == pytest.approx(0.090, abs=0.0005)
    assert (lon - 4.0) * 3600 == pytest.approx(0.554, abs=0.0005)
    assert h == pytest.approx(3.22, abs=0.005)
    la2, lo2, h2 = g.transform_geodetic(55.0, 4.0, 0.0, g.WGS72, g.WGS84, pv)
    assert (la2, lo2, h2) == pytest.approx((lat, lon, h), abs=1e-12)


def test_helmert_sign_convention_trap():
    """[PUBLISHED + INDEPENDENT] EPSG 9607 lists the same shift with rz = -0.554: identical result. Feeding
    the position-vector numbers to the coordinate-frame matrix (or the reverse) does NOT fail loudly; it
    leaves an error of 2*rz*(Y, -X, 0), here about 20 m."""
    xs = g.geodetic_to_ecef(55.0, 4.0, 0.0, g.WGS72)
    pv = g.HelmertParams(0, 0, 4.5, 0, 0, 0.554, 0.219, "position_vector")
    cf = g.HelmertParams(0, 0, 4.5, 0, 0, -0.554, 0.219, "coordinate_frame")
    right = np.array(pv.apply(*xs))
    assert np.array(cf.apply(*xs)) == pytest.approx(right, abs=1e-9)
    assert cf.to_convention("position_vector").rz == pytest.approx(0.554) and pv.to_convention("coordinate_frame").rz == pytest.approx(-0.554)
    trap = g.HelmertParams(0, 0, 4.5, 0, 0, 0.554, 0.219, "coordinate_frame")  # right numbers, wrong convention
    err = np.array(trap.apply(*xs)) - right
    rz = 0.554 * math.pi / (180 * 3600)
    m = 1.000000219
    assert err == pytest.approx(m * np.array([2 * rz * xs[1], -2 * rz * xs[0], 0.0]), abs=1e-6)
    assert np.linalg.norm(err) > 15.0
    # the same trap with an x rotation, so it is not special to rz
    px = g.HelmertParams(0, 0, 0, 1.0, 0, 0, 0, "position_vector")
    cx = g.HelmertParams(0, 0, 0, 1.0, 0, 0, 0, "coordinate_frame")
    d = np.array(px.apply(*xs)) - np.array(cx.apply(*xs))
    assert np.linalg.norm(d) == pytest.approx(2 * math.pi / (180 * 3600) * math.hypot(xs[1], xs[2]), rel=1e-6)


def test_helmert_inverse_exact_and_reversed_parameters():
    """[INDEPENDENT] apply_inverse undoes apply exactly; reversed() (all signs flipped, EPSG's definition)
    is only approximately the inverse: the second-order term is centimetres when the translation is
    hundreds of metres and the rotation a few arc-seconds."""
    p = g.HelmertParams(-533.4, 669.2, -52.5, 0.0, 0.0, 4.28, 9.4, "position_vector")  # EPSG 1852 Timbalai 1948 -> WGS 84 (4), as read on epsg.io
    xs = np.array(g.geodetic_to_ecef(5.0, 115.0, 0.0, g.EVEREST_1830_1967))
    xt = p.apply(*xs)
    assert np.array(p.apply_inverse(*xt)) == pytest.approx(xs, abs=1e-8)
    approx = np.array(p.reversed().apply(*xt))
    miss = np.linalg.norm(approx - xs)
    assert 1e-4 < miss < 0.05  # not zero, not large
    for conv in ("position_vector", "coordinate_frame"):
        q = p.to_convention(conv)
        assert np.array(q.apply(*xs)) == pytest.approx(xt, abs=1e-8)
        assert np.array(q.apply_inverse(*xt)) == pytest.approx(xs, abs=1e-8)
    # array input
    xa = np.stack([xs, xs * 1.0000001])
    out = p.apply(xa[:, 0], xa[:, 1], xa[:, 2])
    assert out[0].shape == (2,)


def test_three_parameter_shift_is_a_pure_translation():
    """[INDEPENDENT] Kertau 1968 -> WGS 84 geocentric translation (-11, 851, 5) m, as read on epsg.io (code 1158)."""
    t = g.geocentric_translation(-11.0, 851.0, 5.0)
    x, y, z = 3.0e6, 4.0e6, 3.0e6
    assert t.apply(x, y, z) == pytest.approx((x - 11.0, y + 851.0, z + 5.0), abs=1e-9)
    assert t.rx == t.ry == t.rz == t.ds_ppm == 0.0
    assert t.apply_inverse(x - 11.0, y + 851.0, z + 5.0) == pytest.approx((x, y, z), abs=1e-9)
    lat, lon, h = g.transform_geodetic(3.0, 101.0, 0.0, g.WGS84, g.WGS84, t)
    # same ellipsoid on both sides, so the horizontal displacement is just the east/north part of the shift
    # at that place (to second order, about 6 cm for an 850 m shift)
    p, l = math.radians(3.0), math.radians(101.0)
    east = -math.sin(l) * -11.0 + math.cos(l) * 851.0
    north = -math.sin(p) * math.cos(l) * -11.0 - math.sin(p) * math.sin(l) * 851.0 + math.cos(p) * 5.0
    de = math.radians(lon - 101.0) * 6378137.0 * math.cos(p)
    dn = math.radians(lat - 3.0) * g.WGS84.a * (1 - g.WGS84.e2) / (1 - g.WGS84.e2 * math.sin(p) ** 2) ** 1.5
    assert de == pytest.approx(east, abs=0.2) and dn == pytest.approx(north, abs=0.2)


def test_helmert_validation_and_warnings():
    for kw in (dict(tx=float("nan")), dict(tz=2e6), dict(rx=4000.0), dict(ds_ppm=2e4), dict(convention="bursa")):
        with pytest.raises(ValueError):
            g.HelmertParams(**kw)
    assert g.HelmertParams().warnings() == []
    w = g.HelmertParams(5000.0, 0, 0, 20.0, 0, 0, 500.0).warnings()
    assert len(w) == 3
    d = g.HelmertParams(1, 2, 3, 0.1, 0.2, 0.3, 0.4, "coordinate_frame", "x").to_dict()
    assert g.HelmertParams.from_dict(d) == g.HelmertParams(1, 2, 3, 0.1, 0.2, 0.3, 0.4, "coordinate_frame", "x")


def test_no_national_parameters_are_stored():
    """GDM2000 / JUPEM values must be entered by the user: nothing in the module offers them."""
    names = " ".join(n for n in dir(g)).lower()
    assert "gdm" not in names and "jupem" not in names and "kertau_to" not in names


# =============================================================================================
# 4. Geodesics
# =============================================================================================
# Karney's GeographicLib test set, first 12 columns of the first 9 used here:
# lat1, lon1, azi1, lat2, lon2, azi2, s12, a12 (deg), m12 -- rows 0..19 of GeographicLib's test_geodesic.py
KARNEY = [
    [35.60777, -139.44815, 111.098748429560326, -11.17491, -69.95921, 129.289270889708762, 8935244.5604818305],
    [55.52454, 106.05087, 22.020059880982801, 77.03196, 197.18234, 109.112041110671519, 4105086.1713924406],
    [-21.97856, 142.59065, -32.44456876433189, 41.84138, 98.56635, -41.84359951440466, 8394328.894657671],
    [-66.99028, 112.2363, 173.73491240878403, -12.70631, 285.90344, 2.512956620913668, 11150344.2312080241],
    [-17.42761, 173.34268, -159.033557661192928, -15.84784, 5.93557, -20.787484651536988, 16076603.1631180673],
    [32.84994, 48.28919, 150.492927788121982, -56.28556, 202.29132, 48.113449399816759, 16727068.9438164461],
    [6.96833, 52.74123, 92.581585386317712, -7.39675, 206.17291, 90.721692165923907, 17102477.2496958388],
    [-50.56724, -16.30485, -105.439679907590164, -33.56571, -94.97412, -47.348547835650331, 6455670.5118668696],
    [-58.93002, -8.90775, 140.965397902500679, -8.91104, 133.13503, 19.255429433416599, 11756066.0219864627],
    [-68.82867, -74.28391, 93.774347763114881, -50.63005, -8.36685, 34.65564085411343, 3956936.926063544],
    [-10.62672, -32.0898, -86.426713286747751, 5.883, -134.31681, -80.473780971034875, 11470869.3864563009],
    [-21.76221, 166.90563, 29.319421206936428, 48.72884, 213.97627, 43.508671946410168, 9098627.3986554915],
    [-19.79938, -174.47484, 71.167275780171533, -11.99349, -154.35109, 65.589099775199228, 2319004.8601169389],
    [-11.95887, -116.94513, 92.712619830452549, 4.57352, 7.16501, 78.64960934409585, 13834722.5801401374],
    [-87.85331, 85.66836, -65.120313040242748, 66.48646, 16.09921, -4.888658719272296, 17286615.3147144645],
    [1.74708, 128.32011, -101.584843631173858, -11.16617, 11.87109, -86.325793296437476, 12942901.1241347408],
    [-25.72959, -144.90758, -153.647468693117198, -57.70581, -269.17879, -48.343983158876487, 9413446.7452453107],
    [-41.22777, 122.32875, 14.285113402275739, -7.57291, 130.37946, 10.805303085187369, 3812686.035106021],
    [11.01307, 138.25278, 79.43682622782374, 6.62726, 247.05981, 103.708090215522657, 11911190.819018408],
    [-29.47124, 95.14681, -163.779130441688382, -27.46601, -69.15955, -15.909335945554969, 13487015.8381145492],
]
_G = g.Geodesic(g.WGS84)


@pytest.mark.parametrize("row", KARNEY)
def test_karney_geodesic_test_set_inverse_and_direct(row):
    """[PUBLISHED] 20 rows of GeographicLib's test set (lat/lon/azimuths in degrees, s12 in metres). The
    reference azimuths and lengths are given to 1e-10 or better; we agree to a few nanometres."""
    lat1, lon1, azi1, lat2, lon2, azi2, s12 = row
    s, a1, a2 = _G.inverse(lat1, lon1, lat2, lon2)
    assert s == pytest.approx(s12, abs=3e-8)
    assert _w(a1 - azi1) == pytest.approx(0.0, abs=1e-11) and _w(a2 - azi2) == pytest.approx(0.0, abs=1e-11)
    la, lo, a = _G.direct(lat1, lon1, azi1, s12)
    assert la == pytest.approx(lat2, abs=1e-11)
    assert _w(lo - lon2) == pytest.approx(0.0, abs=1e-11) and _w(a - azi2) == pytest.approx(0.0, abs=1e-11)


def test_karney_named_cases_including_antipodal():
    """[PUBLISHED] GeodSolve cases from GeographicLib's test_geodesic.py (rounded values as printed there)."""
    s, a1, a2 = _G.inverse(40.6, -73.8, 49.01666667, 2.55)  # JFK -> Paris area (GeodSolve0)
    _close((a1, a2, s), (53.47022, 111.59367, 5853226.0), (5e-6, 5e-6, 0.5))
    lat, lon, azi = _G.direct(40.63972222, -73.77888889, 53.5, 5850e3)  # GeodSolve1
    assert (lat, lon, azi) == pytest.approx((49.01467, 2.56106, 111.62947), abs=6e-6)
    s, a1, a2 = _G.inverse(36.493349428792, 0, 36.49334942879201, 0.0000008)  # GeodSolve4: 0.07 m line
    assert s == pytest.approx(0.072, abs=5e-4)
    _close(_G.inverse(-(41 + 19 / 60), 174 + 49 / 60, 40 + 58 / 60, -(5 + 30 / 60)),  # GeodSolve76 Wellington -> Salamanca
           (19960543.857179, 160.39137649664, 19.50042925176), (1e-5, 1e-9, 1e-9))
    _close(_G.inverse(27.2, 0, -27.1, 179.5), (19974354.765767, 45.82468716758, 134.22776532670), (1e-5, 1e-9, 1e-9))
    assert _G.inverse(45, 0, -45, 179.572719)[0] == pytest.approx(19987083.007, abs=0.002)  # GeodSolve99, near antipodal
    for lat1, lat2, lon2, s12 in ((88.202499451857, -88.202499451857, 179.981022032992859592, 20003898.214),
                                  (89.262080389218, -89.262080389218, 179.992207982775375662, 20003925.854),
                                  (89.333123580033, -89.333123580033, 179.99295812360148422, 20003926.881),
                                  (56.320923501171, -56.320923501171, 179.664747671772880215, 19993558.287),
                                  (52.784459512564, -52.784459512564, 179.634407464943777557, 19991596.095),
                                  (48.522876735459, -48.522876735459, 179.599720456223079643, 19989144.774)):
        assert _G.inverse(lat1, 0, lat2, lon2)[0] == pytest.approx(s12, abs=0.002)  # GeodSolve6, 9, 10, 11
    # GeodSolve33: equatorial and meridional edge cases, 0 -> 179, 179.5, 180
    _close(_G.inverse(0, 0, 0, 179), (19926189.0, 90.0, 90.0), (1.0, 1e-9, 1e-9))
    s, a1, a2 = _G.inverse(0, 0, 0, 179.5)
    _close((a1, a2, s), (55.96650, 124.03350, 19980862.0), (1e-5, 1e-5, 1.0))
    s, a1, a2 = _G.inverse(0, 0, 0, 180)
    assert s == pytest.approx(20003931.0, abs=1.0) and abs(a1) < 1e-9 and abs(abs(a2) - 180.0) < 1e-9
    s, a1, a2 = _G.inverse(0, 0, 1, 180)
    assert s == pytest.approx(19893357.0, abs=1.0) and abs(a1) < 1e-9 and abs(abs(a2) - 180.0) < 1e-9
    # GeodSolve73: backwards over the pole;  GeodSolve5: ends exactly at the pole
    lat, lon, azi = _G.direct(90, 10, 180, -1e6)
    _close((lat, abs(lon), azi), (81.04623, 170.0, 0.0), (1e-5, 1e-9, 1e-9))
    assert _G.direct(0.01777745589997, 30, 0, 10e6)[0] == pytest.approx(90.0, abs=1e-9)


def test_pole_to_pole_and_meridian_values():
    """[INDEPENDENT] Pole to pole along any meridian is twice the quadrant 10001965.729 m."""
    assert _G.inverse(90, 0, -90, 0)[0] == pytest.approx(2 * g.WGS84.meridian_arc(90.0), abs=1e-8)
    assert _G.inverse(-90, 0, 90, 123)[0] == pytest.approx(2 * g.WGS84.meridian_arc(90.0), abs=1e-8)
    s, a1, a2 = _G.inverse(0, 100, 1, 100)
    assert s == pytest.approx(g.WGS84.meridian_arc(1.0), abs=1e-8) and abs(a1) < 1e-9 and abs(a2) < 1e-9
    s, a1, a2 = _G.inverse(0, 100, 0, 101)
    assert s == pytest.approx(g.WGS84.a * math.pi / 180.0, abs=1e-8)  # 1 degree of equator = 111319.491 m
    assert (a1, a2) == pytest.approx((90.0, 90.0), abs=1e-12)
    assert _G.inverse(10.0, 20.0, 10.0, 20.0) == (0.0, 0.0, 0.0)  # zero length: azimuth undefined, reported as 0


def test_sphere_matches_great_circle_formulas():
    """[INDEPENDENT] On a sphere the answer is the haversine great circle."""
    R = 6371000.0
    gs = g.Geodesic(g.Ellipsoid("sphere", R))
    rng = np.random.default_rng(8)
    for _ in range(60):
        la1, la2 = rng.uniform(-80, 80, 2)
        lo1, lo2 = rng.uniform(-179, 179, 2)
        p1, p2, dl = map(math.radians, (la1, la2, lo2 - lo1))
        c = math.acos(max(-1.0, min(1.0, math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl))))
        s, a1, a2 = gs.inverse(la1, lo1, la2, lo2)
        assert s == pytest.approx(R * c, abs=1e-6)
        la, lo, a = gs.direct(la1, lo1, a1, s)
        assert la == pytest.approx(la2, abs=1e-11) and _w(lo - lo2) == pytest.approx(0.0, abs=1e-11)


def _vincenty_inverse(ell, lat1, lon1, lat2, lon2, max_iter=200):
    """Textbook Vincenty inverse, kept here as an independent algorithm. Returns None when it does not converge."""
    a, f, b = ell.a, ell.f, ell.b
    L = math.radians(lon2 - lon1)
    U1, U2 = math.atan((1 - f) * math.tan(math.radians(lat1))), math.atan((1 - f) * math.tan(math.radians(lat2)))
    sU1, cU1, sU2, cU2 = math.sin(U1), math.cos(U1), math.sin(U2), math.cos(U2)
    lam = L
    for _ in range(max_iter):
        sl, cl = math.sin(lam), math.cos(lam)
        ss = math.hypot(cU2 * sl, cU1 * sU2 - sU1 * cU2 * cl)
        if ss == 0:
            return 0.0
        cs = sU1 * sU2 + cU1 * cU2 * cl
        sig = math.atan2(ss, cs)
        sa = cU1 * cU2 * sl / ss
        c2a = 1 - sa * sa
        c2sm = cs - 2 * sU1 * sU2 / c2a if c2a != 0 else 0.0
        C = f / 16 * c2a * (4 + f * (4 - 3 * c2a))
        new = L + (1 - C) * f * sa * (sig + C * ss * (c2sm + C * cs * (-1 + 2 * c2sm ** 2)))
        if abs(new - lam) < 1e-12:
            lam = new
            break
        lam = new
    else:
        return None
    u2 = c2a * (a * a - b * b) / (b * b)
    A = 1 + u2 / 16384 * (4096 + u2 * (-768 + u2 * (320 - 175 * u2)))
    B = u2 / 1024 * (256 + u2 * (-128 + u2 * (74 - 47 * u2)))
    ds = B * ss * (c2sm + B / 4 * (cs * (-1 + 2 * c2sm ** 2) - B / 6 * c2sm * (-3 + 4 * ss ** 2) * (-3 + 4 * c2sm ** 2)))
    return b * A * (sig - ds)


def test_against_vincenty_and_vincenty_failure_case():
    """[INDEPENDENT] Away from the antipode Vincenty (about 0.1 mm accurate) agrees with us. Near the
    antipode Vincenty's iteration does not converge, which is the documented failure case that this
    solver handles (see the published GeodSolve33 numbers above for 0,0 -> 0,179.5)."""
    rng = np.random.default_rng(11)
    checked = 0
    for _ in range(150):
        la1, la2 = rng.uniform(-85, 85, 2)
        lo1 = rng.uniform(-180, 180)
        lo2 = lo1 + rng.uniform(-170, 170)
        v = _vincenty_inverse(g.WGS84, la1, lo1, la2, lo2)
        if v is None:
            continue
        checked += 1
        assert _G.inverse(la1, lo1, la2, lo2)[0] == pytest.approx(v, abs=5e-4)
    assert checked > 100
    for pair in ((0.0, 0.0, 0.5, 179.7), (0.0, 0.0, 0.0, 179.8), (10.0, 0.0, -10.1, 179.9)):
        assert _vincenty_inverse(g.WGS84, *pair, max_iter=1000) is None  # Vincenty never converges here
        s, a1, a2 = _G.inverse(*pair)
        la, lo, a = _G.direct(pair[0], pair[1], a1, s)
        assert (la, lo) == pytest.approx(pair[2:], abs=1e-9)
        # never longer than the better of the two routes through a pole
        m1, m2 = g.WGS84.meridian_arc(pair[0]), g.WGS84.meridian_arc(pair[2])
        assert s <= 2 * g.WGS84.meridian_arc(90.0) - abs(m1 + m2) + 1e-6


@pytest.mark.parametrize("kind", ["random", "near_antipodal", "near_pole", "short"])
def test_inverse_direct_roundtrip_hard_regions(kind):
    """[ROUNDTRIP] inverse then direct lands back on point 2 (chord distance in 3D) to well under a micrometre."""
    rng = np.random.default_rng(21)
    n = 120
    if kind == "random":
        la1, lo1, la2, lo2 = rng.uniform(-90, 90, n), rng.uniform(-180, 180, n), rng.uniform(-90, 90, n), rng.uniform(-180, 180, n)
    elif kind == "near_antipodal":
        la1, lo1 = rng.uniform(-80, 80, n), rng.uniform(-180, 180, n)
        la2, lo2 = -la1 + rng.uniform(-0.5, 0.5, n), lo1 + 180 + rng.uniform(-0.6, 0.6, n)
    elif kind == "near_pole":
        la1, lo1, la2, lo2 = rng.uniform(-90, -89.99, n), rng.uniform(-180, 180, n), rng.uniform(-90, 90, n), rng.uniform(-180, 180, n)
    else:
        la1, lo1 = rng.uniform(-80, 80, n), rng.uniform(-180, 180, n)
        la2, lo2 = la1 + rng.uniform(-1e-4, 1e-4, n), lo1 + rng.uniform(-1e-4, 1e-4, n)
    s, a1, a2 = _G.inverse(la1, lo1, la2, lo2)
    assert s.shape == (n,)
    la, lo, az = _G.direct(la1, lo1, a1, s)
    p = np.array(g.geodetic_to_ecef(la, lo, 0.0))
    q = np.array(g.geodetic_to_ecef(la2, lo2, 0.0))
    assert np.linalg.norm(p - q, axis=0).max() < 1e-6
    # the chord can never exceed the geodesic and is close to it for short lines
    assert np.all(np.linalg.norm(q - np.array(g.geodetic_to_ecef(la1, lo1, 0.0)), axis=0) <= s + 1e-6)
    # symmetry: reversing the line gives the same length and swapped (reversed) azimuths
    s_r, b1, b2 = _G.inverse(la2, lo2, la1, lo1)
    assert np.allclose(s_r, s, atol=1e-6)
    if kind != "near_pole":
        assert np.all(np.abs(_w(b1 - a2 - 180.0)) < 1e-6) or kind == "short"


def test_direct_longer_than_the_earth_and_backwards():
    """[INDEPENDENT] Walking exactly the equator's circumference returns to the start; negative distance reverses."""
    c = 2 * math.pi * g.WGS84.a
    la, lo, az = _G.direct(0.0, 10.0, 90.0, c)
    assert la == pytest.approx(0.0, abs=1e-12) and _w(lo - 10.0) == pytest.approx(0.0, abs=1e-9) and az == pytest.approx(90.0, abs=1e-9)
    la, lo, az = _G.direct(0.0, 10.0, 90.0, -1000.0)
    la2, lo2, az2 = _G.direct(0.0, 10.0, 270.0, 1000.0)
    assert (la, lo) == pytest.approx((la2, lo2), abs=1e-12) and _w(az - 90.0 + 0.0) == pytest.approx(0.0, abs=1e-9)
    # a long mid-latitude line wound round the Earth stays on one geodesic: step twice or once, same point
    a = _G.direct(30.0, 0.0, 60.0, 3.0e7)
    b = _G.direct(*_G.direct(30.0, 0.0, 60.0, 1.5e7)[:2], _G.direct(30.0, 0.0, 60.0, 1.5e7)[2], 1.5e7)
    assert a[:2] == pytest.approx(b[:2], abs=1e-9) or _w(a[1] - b[1]) == pytest.approx(0.0, abs=1e-9)


def test_geodesic_input_validation_and_nan():
    with pytest.raises(ValueError):
        _G.inverse(91.0, 0, 0, 0)
    with pytest.raises(ValueError):
        _G.direct(-91.0, 0, 0, 10.0)
    assert all(math.isnan(v) for v in _G.inverse(np.nan, 0, 0, 0))
    assert all(math.isnan(v) for v in _G.direct(0, 0, np.nan, 5.0))
    assert _G.distance(0, 100, 0, 101) == pytest.approx(111319.4908, abs=1e-3)


def test_other_ellipsoids_roundtrip():
    """[ROUNDTRIP] Works on any registered ellipsoid (Everest 1830 Modified for Kertau work, Airy)."""
    for ell in (g.EVEREST_1830_MODIFIED, g.AIRY_1830, g.GRS80, g.CLARKE_1880_RGS):
        gg = g.Geodesic(ell)
        s, a1, a2 = gg.inverse(3.0, 101.0, 1.5, 110.5)
        la, lo, _ = gg.direct(3.0, 101.0, a1, s)
        assert (la, lo) == pytest.approx((1.5, 110.5), abs=1e-11)
    # GRS80 differs from WGS84 by a fraction of a millimetre over 1000 km
    s1 = g.Geodesic(g.WGS84).distance(0, 100, 5, 109)
    s2 = g.Geodesic(g.GRS80).distance(0, 100, 5, 109)
    assert 0 < abs(s1 - s2) < 1e-3


# -- Route / KP ---------------------------------------------------------------------------------
def test_route_length_known_distances():
    """[INDEPENDENT] Along the equator and a meridian the length has closed forms."""
    lat = [0.0, 0.0, 0.0]
    lon = [100.0, 100.5, 101.0]
    assert g.route_length(lat, lon) == pytest.approx(g.WGS84.a * math.pi / 180.0, abs=1e-8)
    assert g.cumulative_distance(lat, lon) == pytest.approx([0.0, g.WGS84.a * math.pi / 360.0, g.WGS84.a * math.pi / 180.0], abs=1e-8)
    assert g.route_length([0.0, 1.0, 3.0], [100.0, 100.0, 100.0]) == pytest.approx(g.WGS84.meridian_arc(3.0), abs=1e-8)


def test_route_kp_is_ellipsoidal_not_grid_distance():
    """[INDEPENDENT] On the UTM central meridian grid distance is 0.9996 of the true distance; KP must be the true one."""
    lat = [2.0, 2.2]
    lon = [105.0, 105.0]
    true = g.route_length(lat, lon)
    p = g.utm_projection(48)
    (E0, N0), (E1, N1) = p.forward(lat[0], lon[0]), p.forward(lat[1], lon[1])
    assert math.hypot(E1 - E0, N1 - N0) / true == pytest.approx(0.9996, abs=1e-9)
    assert true == pytest.approx(g.WGS84.meridian_arc(2.2) - g.WGS84.meridian_arc(2.0), abs=1e-8)


def _dog_leg():
    lat = [2.50, 2.80, 3.10, 3.00, 3.40]
    lon = [101.0, 101.4, 101.9, 102.6, 103.0]  # crosses the 47/48 zone boundary on purpose
    return np.array(lat), np.array(lon)


def test_route_cumulative_kp_offset_and_factor():
    lat, lon = _dog_leg()
    r = g.Route(lat, lon, kp_start=12.5)
    seg = [g.Geodesic().distance(lat[i], lon[i], lat[i + 1], lon[i + 1]) for i in range(len(lat) - 1)]
    assert r.cumulative_m == pytest.approx(np.concatenate([[0], np.cumsum(seg)]), abs=1e-9)
    assert r.kp == pytest.approx(12.5 + r.cumulative_m / 1000.0)
    assert r.length_m == pytest.approx(sum(seg))
    r2 = g.Route(lat, lon, kp_start=0.0, kp_factor=1.001)
    assert r2.kp[-1] == pytest.approx(1.001 * r.length_m / 1000.0)
    la, lo, _az = r2.position_at_kp(r2.kp[2])
    assert (la, lo) == pytest.approx((lat[2], lon[2]), abs=1e-9)


def test_position_at_kp_roundtrip_and_vertices():
    """[ROUNDTRIP + INDEPENDENT] The point returned for a KP lies on the route and the along-route distance
    to it, measured back with the inverse solver, equals the KP."""
    lat, lon = _dog_leg()
    r = g.Route(lat, lon, kp_start=100.0)
    for i in range(len(lat)):  # vertices come back exactly
        la, lo, _ = r.position_at_kp(r.kp[i])
        assert (la, lo) == pytest.approx((lat[i], lon[i]), abs=1e-9)
    kps = np.linspace(r.kp[0], r.kp[-1], 57)
    la, lo, az = r.position_at_kp(kps)
    assert la.shape == (57,)
    geo_ = g.Geodesic()
    for k, a, b in zip(kps, la, lo):
        i = min(np.searchsorted(r.kp, k, side="right") - 1, len(lat) - 2)
        along = r.cumulative_m[i] + geo_.distance(lat[i], lon[i], a, b)
        assert along == pytest.approx((k - 100.0) * 1000.0, abs=1e-6)
        # and the point is on the geodesic leg: distances add up to the leg length
        assert geo_.distance(lat[i], lon[i], a, b) + geo_.distance(a, b, lat[i + 1], lon[i + 1]) == pytest.approx(r.segment_length_m[i], abs=1e-6)
    # route azimuth at a point inside a straight meridian leg
    rr = g.Route([0.0, 2.0], [100.0, 100.0])
    assert rr.position_at_kp(rr.kp[-1] / 2)[2] == pytest.approx(0.0, abs=1e-9)
    # the exact kilometre value: 10 km along the equator is 10000/a radians of longitude
    eq = g.Route([0.0, 0.0], [100.0, 101.0])
    la, lo, az = eq.position_at_kp(10.0)
    assert lo - 100.0 == pytest.approx(math.degrees(10000.0 / g.WGS84.a), abs=1e-12) and la == pytest.approx(0.0, abs=1e-12) and az == pytest.approx(90.0)


def test_position_at_kp_range_checks_and_degenerate_routes():
    lat, lon = _dog_leg()
    r = g.Route(lat, lon)
    with pytest.raises(ValueError):
        r.position_at_kp(-0.5)
    with pytest.raises(ValueError):
        r.position_at_kp(r.kp[-1] + 1.0)
    la, lo, _ = r.position_at_kp(r.kp[-1] + 1.0, extrapolate=True)  # continues the last leg
    assert g.Geodesic().distance(lat[-1], lon[-1], la, lo) == pytest.approx(1000.0, abs=1e-6)
    la, lo, _ = r.position_at_kp(r.kp[-1])  # the very end is allowed
    assert (la, lo) == pytest.approx((lat[-1], lon[-1]), abs=1e-9)
    # a repeated vertex makes a zero-length leg that must not break KP lookup
    rd = g.Route([0.0, 0.0, 0.0], [100.0, 100.0, 101.0])
    assert rd.segment_length_m[0] == 0.0
    la, lo, _ = rd.position_at_kp(5.0)
    assert (la, lo) == pytest.approx((0.0, 100.0 + math.degrees(5000.0 / g.WGS84.a)), abs=1e-12)
    for bad in (([0.0], [0.0]), ([0.0, 1.0], [0.0]), ([0.0, np.nan], [0.0, 1.0])):
        with pytest.raises(ValueError):
            g.Route(*bad)
    with pytest.raises(ValueError):
        g.Route([0, 1], [0, 1], kp_factor=0.0)
    with pytest.raises(ValueError):
        g.Route([0, 0], [100, 100]).position_at_kp(0.0)


# =============================================================================================
# 5. Custom CRS container
# =============================================================================================
def _crs():
    return g.CustomCRS(
        name="Test Local TM", ellipsoid=g.EVEREST_1830_MODIFIED, projection=g.TMParams(0.0, 102.0, 0.9999, 100000.0, 200000.0),
        datum_name="Test datum",
        datum_shift=g.HelmertParams(10.0, -20.0, 30.0, 0.1, 0.0, 1.0, 2.0, "coordinate_frame", "synthetic"),
        datum_shift_source="synthetic numbers for a unit test, NOT a real datum", area_of_use=(0.5, 99.0, 7.5, 105.0), remarks="x")


def test_custom_crs_forward_inverse_and_utm_factory():
    c = g.CustomCRS.utm(48, True)
    assert c.name == "WGS 84 / UTM zone 48N"
    assert c.forward(3.0, 105.5) == pytest.approx(g.utm_projection(48).forward(3.0, 105.5), abs=1e-9)
    lat, lon = c.inverse(*c.forward(3.0, 105.5))
    assert (lat, lon) == pytest.approx((3.0, 105.5), abs=1e-10)
    s = g.CustomCRS.utm(48, False, g.GRS80)
    assert s.projection.fn == 1e7 and s.ellipsoid is g.GRS80
    with pytest.raises(ValueError):
        g.CustomCRS("geographic only", g.WGS84).projector()


def test_custom_crs_json_roundtrip(tmp_path):
    c = _crs().validate()
    path = tmp_path / "crs.json"
    c.save(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["format"] == g.CRS_FORMAT and raw["version"] == 1
    assert raw["ellipsoid"]["semi_major_axis"] == 6377304.063 and raw["ellipsoid"]["inverse_flattening"] == 300.8017
    assert raw["projection"]["method"] == "transverse_mercator" and raw["projection"]["false_easting"] == 100000.0
    assert g.CustomCRS.load(path) == c
    geo_only = g.CustomCRS("Just geographic", g.GRS80)
    geo_only.save(path)
    assert g.CustomCRS.load(path) == geo_only


def test_custom_crs_datum_shift_path_is_user_supplied():
    c = _crs()
    lat, lon, h = c.to_wgs84(3.0, 101.5, 0.0)
    la, lo, hh = c.from_wgs84(lat, lon, h)
    assert (la, lo, hh) == pytest.approx((3.0, 101.5, 0.0), abs=1e-8)  # exact inverse, not the sign-flipped approximation
    assert math.hypot((lat - 3.0) * 110574.0, (lon - 101.5) * 111320.0) > 10.0  # it actually moved
    none = g.CustomCRS("no shift", g.EVEREST_1830_MODIFIED)
    with pytest.raises(ValueError, match="datum shift"):
        none.to_wgs84(3.0, 101.5)
    with pytest.raises(ValueError, match="datum shift"):
        none.from_wgs84(3.0, 101.5)
    c2 = g.CustomCRS("x", g.WGS84, datum_shift=g.geocentric_translation(1.0, 2.0, 3.0))
    assert any("source" in w for w in c2.warnings())  # an undocumented shift gets flagged
    assert not any("source" in w for w in _crs().warnings())


@pytest.mark.parametrize("mutate", [
    lambda c: setattr(c, "name", " "),
    lambda c: setattr(c, "projection", g.TMParams(0.0, 102.0, 0.0, 0.0, 0.0)),         # k0 = 0
    lambda c: setattr(c, "projection", g.TMParams(95.0, 102.0, 1.0, 0.0, 0.0)),        # latitude of origin
    lambda c: setattr(c, "projection", g.TMParams(0.0, 200.0, 1.0, 0.0, 0.0)),         # central meridian
    lambda c: setattr(c, "projection", g.TMParams(0.0, 102.0, 1.0, float("nan"), 0.0)),
    lambda c: setattr(c, "projection", g.TMParams(0.0, 102.0, 1.0, 5e9, 0.0)),
    lambda c: setattr(c, "area_of_use", (10.0, 99.0, 5.0, 105.0)),                     # south > north
    lambda c: setattr(c, "area_of_use", (0.0, 99.0, 95.0, 105.0)),
    lambda c: setattr(c, "area_of_use", (0.0, 99.0, 5.0)),
])
def test_custom_crs_validation_rejects_impossible_values(mutate):
    c = _crs()
    mutate(c)
    with pytest.raises(ValueError):
        c.validate()
    with pytest.raises(ValueError):
        c.to_dict()


def test_custom_crs_load_rejects_bad_files(tmp_path):
    good = _crs().to_dict()
    cases = []
    d = dict(good, format="something else"); cases.append(d)
    d = dict(good, version=99); cases.append(d)
    d = json.loads(json.dumps(good)); d["ellipsoid"]["inverse_flattening"] = 1.0; cases.append(d)
    d = json.loads(json.dumps(good)); d["projection"]["k0"] = -1.0; cases.append(d)
    d = json.loads(json.dumps(good)); d["datum_shift_to_wgs84"]["rz_arcsec"] = 1e6; cases.append(d)
    d = json.loads(json.dumps(good)); d["projection"]["method"] = "lambert"; cases.append(d)
    for i, d in enumerate(cases):
        p = tmp_path / f"bad{i}.json"
        p.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(ValueError):
            g.CustomCRS.load(p)


def test_projjson_matches_the_proj_documentation_example():
    """[PUBLISHED] The PROJ PROJJSON page's EPSG:32631 example: same structure, method 9807, parameter
    names/values/units/EPSG codes, ellipsoid numbers and axes. (Not run through PROJ itself.)"""
    j = g.CustomCRS.utm(31, True, name="WGS 84 / UTM zone 31N").to_projjson()
    assert j["type"] == "ProjectedCRS" and j["name"] == "WGS 84 / UTM zone 31N"
    assert j["base_crs"]["type"] == "GeographicCRS"
    assert j["base_crs"]["datum"]["ellipsoid"] == {"name": "WGS 84", "semi_major_axis": 6378137.0, "inverse_flattening": 298.257223563}
    axes = j["base_crs"]["coordinate_system"]["axis"]
    assert [a["abbreviation"] for a in axes] == ["Lat", "Lon"] and axes[0]["direction"] == "north"
    conv = j["conversion"]
    assert conv["method"] == {"name": "Transverse Mercator", "id": {"authority": "EPSG", "code": 9807}}
    expected = [("Latitude of natural origin", 0.0, "degree", 8801), ("Longitude of natural origin", 3.0, "degree", 8802),
                ("Scale factor at natural origin", 0.9996, "unity", 8805), ("False easting", 500000.0, "metre", 8806),
                ("False northing", 0.0, "metre", 8807)]
    got = [(p["name"], p["value"], p["unit"], p["id"]["code"]) for p in conv["parameters"]]
    assert got == expected
    assert [a["abbreviation"] for a in j["coordinate_system"]["axis"]] == ["E", "N"]
    json.dumps(j)  # serialisable
    geo_j = g.CustomCRS("Plain", g.Ellipsoid("sphere", 6371000.0)).to_projjson()
    assert geo_j["type"] == "GeographicCRS" and geo_j["datum"]["ellipsoid"]["radius"] == 6371000.0


# =============================================================================================
# 6. Optional independent checks (skipped when the libraries are not installed)
# =============================================================================================
def test_optional_pyproj_utm_cross_check():
    pyproj = pytest.importorskip("pyproj")
    rng = np.random.default_rng(4)
    for zone in (46, 47, 48, 49, 50, 51):
        tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:326{zone}", always_xy=True)
        lat, lon = rng.uniform(-60, 60, 200), (zone * 6 - 183) + rng.uniform(-3, 3, 200)
        E, N = tr.transform(lon, lat)
        E2, N2 = g.utm_projection(zone).forward(lat, lon)
        assert np.abs(E - E2).max() < 1e-4 and np.abs(N - N2).max() < 1e-4


def test_optional_geographiclib_cross_check():
    gl = pytest.importorskip("geographiclib.geodesic")
    rng = np.random.default_rng(6)
    for _ in range(100):
        la1, la2 = rng.uniform(-89, 89, 2)
        lo1, lo2 = rng.uniform(-180, 180, 2)
        r = gl.Geodesic.WGS84.Inverse(la1, lo1, la2, lo2)
        s, a1, a2 = _G.inverse(la1, lo1, la2, lo2)
        assert s == pytest.approx(r["s12"], abs=1e-7) and _w(a1 - r["azi1"]) == pytest.approx(0.0, abs=1e-9)
