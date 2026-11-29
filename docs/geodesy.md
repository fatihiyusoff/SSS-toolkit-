# Geodesy core (`sidescan/geodesy.py`)

GUI-free geodetic foundation for the survey suite. numpy and scipy only; no pyproj, GDAL or
Numba. It imports nothing else from `sidescan`, so any module (side scan, sub-bottom,
magnetometer, multibeam) or a future Qt front end can use it. The older `sidescan/geo.py` is left
untouched.

Units at the public interface: degrees, metres, KP in kilometres. Latitude north-positive,
longitude east-positive, azimuth clockwise from true north.

## What is in it

| Area | Main names |
|---|---|
| Ellipsoids | `Ellipsoid`, `WGS84`, `GRS80`, `WGS72`, `AIRY_1830`, `CLARKE_1880_RGS`, `EVEREST_1830_MODIFIED` (Kertau 1968), `EVEREST_1830_1967` (Timbalai 1948), `EVEREST_1830_RSO_1969`, `get_ellipsoid()` |
| Transverse Mercator | `TransverseMercator(ellipsoid, lon0, k0, fe, fn, lat0)` with `.forward`, `.inverse`, `.forward_full` (adds grid convergence and point scale) |
| UTM | `utm_zone(lat, lon)` (Norway and Svalbard exceptions), `utm_zones_spanned`, `utm_latitude_band`, `utm_central_meridian`, `utm_projection`, `utm_epsg`, `latlon_to_utm`, `utm_to_latlon` |
| Datums | `geodetic_to_ecef`, `ecef_to_geodetic`, `HelmertParams` (both conventions), `geocentric_translation`, `transform_geodetic` |
| Geodesics and KP | `Geodesic.inverse/direct/distance`, `Route(lat, lon, kp_start, kp_factor)` with `.kp`, `.length_m`, `.position_at_kp`, plus `route_length`, `cumulative_distance` |
| Custom CRS | `CustomCRS`, `TMParams`; `.validate()`, `.save()/.load()` (JSON), `.to_projjson()` |

```python
from sidescan import geodesy as g

E, N = g.utm_projection(48).forward(3.8077, 103.3260)      # WGS 84 / UTM 48N
E, N, gamma, k = g.utm_projection(48).forward_full(3.8077, 103.3260)
zone = g.utm_zone(60.0, 5.0)                                # 32, Norway exception

route = g.Route(lat, lon, kp_start=0.0)                     # geodesic legs on WGS 84
lat_k, lon_k, azimuth = route.position_at_kp(12.345)        # position at KP 12.345

crs = g.CustomCRS.utm(48, True)
crs.save("project_crs.json"); crs2 = g.CustomCRS.load("project_crs.json")
```

## Conventions worth knowing

* **Grid convergence** `gamma` is positive east of the central meridian in the northern
  hemisphere (EPSG and GeographicLib sign): true azimuth = grid bearing + gamma. Geoscience
  Australia's manual prints the opposite sign; the test for the Flinders Peak example accounts
  for that.
* **KP is ellipsoidal.** `Route` measures true geodesic distance, not UTM grid distance. On a
  UTM central meridian the grid is 0.04 % short (k0 = 0.9996), about 0.4 m per km; a test pins
  this. `kp_factor` is provided only because some packages apply one; leave it at 1.0 unless a
  project document says otherwise. Legs are geodesics (not rhumb lines, not grid straight
  lines): if an RPL is defined with another leg type the KPs will differ slightly.
* **Transverse Mercator range.** Series are accurate to a few nanometres within about 35 degrees
  of the central meridian and to about 10 micrometres at 59 degrees. Beyond 60 degrees from the
  central meridian a `ValueError` is raised rather than returning an inaccurate answer.
  Points exactly at a pole give NaN convergence and scale.
* **UTM zones** come from `utm_zone`, which includes the exceptions (zone 32 widened over
  56-64N, 3-12E; Svalbard 72-84N uses 31/33/35/37). Pass `use_exceptions=False` for the plain
  6-degree rule. A survey straddling a boundary should have its zone fixed by the user:
  `utm_zones_spanned` lists what a track touches (Peninsular Malaysia straddles the 47/48
  boundary at 102E). `latlon_to_utm` without a zone uses the median position, like `geo.py`.
* **Helmert sign trap.** `HelmertParams.convention` is `"position_vector"` (EPSG 1033/9606) or
  `"coordinate_frame"` (EPSG 1032/9607). Same numbers with opposite rotation signs. Using the
  wrong one raises no error and leaves 2 x rotation x radius of error (about 31 m per
  arc-second). `to_convention()` converts. `apply_inverse()` is the exact inverse;
  `reversed()` (all signs flipped, the EPSG definition of the reverse operation) is only
  approximate (centimetres for a few hundred metres of translation).

## GDM2000 and other national datums: user-supplied only

No Malaysian (or any national) transformation parameters are stored in this package, and none
were invented. To work between GDM2000 and WGS 84 / ITRF, build a `HelmertParams` from the
official JUPEM document (or the client specification), choose its `convention` from that
document, and attach it to a `CustomCRS` with `datum_shift_source` naming the document:

```python
shift = g.HelmertParams(tx, ty, tz, rx, ry, rz, ds_ppm, convention="position_vector",
                        name="GDM2000 -> ITRF/WGS84 per <document, date>")   # numbers from the document
crs = g.CustomCRS("GDM2000 / my TM", g.GRS80, g.TMParams(0.0, 102.0, 0.9996, 500000.0, 0.0),
                  datum_shift=shift, datum_shift_source="<document, date>")
lat84, lon84, h84 = crs.to_wgs84(lat, lon)
```

`CustomCRS.warnings()` flags a shift with no source recorded and implausibly large values.
The shift is a static Helmert; GDM2000 vs ITRF2014 offsets that depend on epoch (plate motion,
earthquakes) need an epoch-aware transformation that this module does not provide.

## Custom CRS file

JSON with `format = "sidescan.geodesy.crs"`, `version = 1`, an `ellipsoid` object using the
PROJJSON key names (`semi_major_axis`, `inverse_flattening` or `radius`), an optional
`projection` (`method = "transverse_mercator"`, `lat0`, `lon0`, `k0`, `false_easting`,
`false_northing`), an optional `datum_shift_to_wgs84`, `area_of_use` (south, west, north, east),
and free-text fields. `validate()` rejects: empty name, `1/f < 100` or non-finite axes,
`k0` outside 0.5-1.5, latitude of origin outside +-90, central meridian outside +-180,
non-finite or absurd false origin, impossible area boxes, translations above 1000 km, rotations
above 3600 arc-seconds, scale above 10000 ppm. `load()` also rejects wrong format or version.
`to_projjson()` follows the layout of PROJ's own EPSG:32631 example (checked structurally by a
test); the datum shift is not exported yet (PROJJSON would use a BoundCRS).

## How accuracy was established

(a) **Compared with published worked examples that were fetched and read**

* EPSG Transverse Mercator method page (OSGB36 / British National Grid example, Airy 1830):
  50 30 N, 00 30 E gives E 577274.99, N 69740.50; M0 = 5429228.602 and B = 6366914.609;
  the printed h1..h4 are matched by our n^4 cut-off.
* Geoscience Australia GDA technical manual v2.4, Flinders Peak, GRS80, MGA zone 55:
  E 273741.297, N 5796489.777, convergence 1 35 03.65, scale 1.00023056 all matched to the
  printed digits; inverse returns the input.
* EPSG method 9606 page: WGS 72 to WGS 84 Position Vector example (X, Y, Z and the geographic
  result to 0.01 m); the same shift with the coordinate-frame signs (method 9607 parameters).
* EPSG method 9602 page: geographic to geocentric example (WGS 84, 53 48 33.82 N, 2 07 46.38 E, 73 m).
* Karney's GeographicLib test set (20 rows) and about 20 named GeodSolve cases, including
  antipodal ones: lengths agree to a few nanometres, azimuths to 1e-11 degrees.
* Ellipsoid constants (epsg.io mirror of the EPSG registry), Karney's printed alpha_j and beta_j
  (arXiv 1002.1417), PROJ's PROJJSON example (structure, parameter names and codes).
* Wikipedia's UTM article CN Tower example (1 m precision only).

(b) **Checked only by independent maths or round trip**

* The Kruger tables against a numerical Fourier analysis of rectifying vs conformal latitude
  (this caught a misprint: the fetched copy of the paper showed 179/178, the correct term is
  179/168).
* Scale and convergence against central differences of the forward map, using the exact
  meridian arc (elliptic integrals) and parallel radius; grid conformality; the sphere closed
  form; the central meridian equal to the scaled meridian arc.
* Geodesics against a Vincenty implementation in the tests, great-circle formulae on a sphere,
  pole-to-pole and meridian lengths, and inverse/direct round trips in near-antipodal,
  near-pole and very short cases (endpoint miss below 3e-8 m).
* UTM round trips in zones 46-51, both hemispheres, at the zone edges, the equator, 84N, 80S.
* Comparison with `geo.py`: forward agrees within 0.2 micrometre inside a zone, inverse within a
  few micrometres (`geo.py` truncates the series at n^4). The five regression values from the
  earlier research note (KL, Cyberjaya, Kuantan, Kuching, Kota Kinabalu) are reproduced to the
  millimetre; those had been computed without pyproj, so this is two independent codes
  agreeing, not PROJ confirming.

(c) **Not verifiable here**

* Any comparison with PROJ/pyproj (not installable); the optional tests for pyproj and
  geographiclib skip when absent and have not been run.
* Norway/Svalbard longitude limits: Lantmateriet confirms the 56-64N widening; the Svalbard
  widths are confirmed by Wikipedia and the exact longitude limits are derived from them (and
  match common usage), not read from a primary standard.
* Everest 1830 Modified, Everest 1967 etc. were checked only against the registry mirror.
* PROJJSON output has not been loaded into PROJ.
* Real GDM2000 or Kertau/Timbalai Helmert values: deliberately absent.

## Known limits and ideas

* Azimuths of lines shorter than a few metres carry ~1e-7 degrees of rounding noise
  (distances stay at nanometre level).
* Hotine Oblique Mercator (the GDM2000 RSO and BRSO grids) is not implemented; the EPSG 9812
  worked example is the natural golden test when it is.
* Next steps worth considering: KP and DCC of a point against a route (the algorithm is
  sketched in the GIS research note), geoid/vertical offsets, time-dependent (14-parameter)
  Helmert, polygon area on the ellipsoid, and a BoundCRS export of the datum shift.
