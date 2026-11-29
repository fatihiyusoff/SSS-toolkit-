# Vector interchange (`sidescan/vectorio.py`)

Contacts, track / route lines and areas to and from GIS and other survey software. Standard library only; no GUI code.

## Model

`FeatureCollection(features, crs, name)`; `Feature(geometry, properties, id)`; `Geometry(type, coordinates)` with GeoJSON-style
nesting (Point, LineString, Polygon, MultiPoint, MultiLineString, MultiPolygon). Positions are always `(x, y[, z])`, x = lon /
easting. The CRS is a string: `EPSG:4326`, `EPSG:32648` (WGS84 UTM, the only projection converted here: `to_wgs84`, `to_utm`), or
WKT text, or `""` (unknown).

    from sidescan import vectorio as V
    fc = V.contacts_to_collection(book.all())          # lon/lat points, machine keys (V.CONTACT_KEYS)
    V.write_vector(fc, "contacts.gpkg")                 # by extension; returns the files written
    contacts, notes = V.collection_to_contacts(V.read_vector("edited.shp"))
    for issue in V.validate(fc, expected_bounds=(95, -5, 125, 10)): print(issue)

## Formats

| Format | Read | Write | Notes |
|---|---|---|---|
| GeoJSON (RFC 7946) | yes | yes | WGS84 only. Exterior rings CCW, holes CW. `legacy_crs=True` adds the old `crs` member for a projected CRS (not RFC 7946). NaN refused. |
| CSV / XYZ | yes | yes | Delimiter (`, ; tab \| space`), header, `#` / `//` comments, decimal comma, UTF-8 BOM found automatically. Lat / lon as decimal degrees, degrees-decimal-minutes or DMS text; E / N. `geometry="line"` makes a route from rows. Writer: points, or vertices of lines / polygons. |
| GPX 1.1 | yes (1.0 too) | yes | Waypoints, routes, tracks. No polygons (warning). Other properties in an `extensions` block, namespace `urn:sidescan-toolkit:vector:1`. lon must be < 180. |
| KML 2.2 / KMZ | yes | yes | Placemark: name, description, TimeStamp, ExtendedData `Data`, geometry (schema order). Polygons with `innerBoundaryIs`. Read also `SchemaData`. gx:Track, styles, overlays ignored. |
| ESRI Shapefile | yes | yes | .shp .shx .dbf .prj .cpg. 2D point / multipoint / polyline / polygon (Z, M not written; PointZ's Z is read). One geometry kind per file (`write_shapefiles_by_kind` splits). |
| DXF R12 ASCII | yes | yes | POINT, POLYLINE+VERTEX+SEQEND, closed polylines for polygon rings, TEXT labels, layers. Reads LINE and LWPOLYLINE too. No CRS, no attributes, holes not marked. |
| GeoPackage 1.4 | yes | yes | sqlite3. Several layers per file; no R-tree index. |

### Shapefile rules implemented

* Header 100 bytes: file code 9994, file length in 16-bit words (big endian), version 1000, shape type, Xmin Ymin Xmax Ymax, Z and M ranges 0.
* `.shx`: same header, length `50 + 4 n` words, 8 bytes per record (offset in words from 50, content length).
* Polygon: outer rings clockwise, holes counter-clockwise, every ring closed, >= 4 points; lines >= 2 points. Reading assigns a
  counter-clockwise ring to the smallest outer ring that contains it; one that is inside none becomes an outer ring.
* dBase III: version byte 3, date, record count, header length `33 + 32 f`, record length (+1 delete flag), 32-byte descriptors, 0x0D, 0x1A end.
  Field names <= 10 ASCII characters, unique ignoring case (`dbf_field_names`; longer names are cut and numbered, with a warning).
  Types: text C up to 254 bytes (cut on a UTF-8 character boundary), numbers N up to 19 wide with only the decimals needed, logical L, date D.
  Text is UTF-8 and the `.cpg` says so; on reading the `.cpg`, then the header's language byte, then UTF-8 / cp1252 are tried.
* `.prj`: ESRI WKT for WGS84 and WGS84 UTM zones; other EPSG codes get no `.prj` (warning). `CONTACT_DBF_NAMES` gives the fixed field names for contacts
  (the same short names `contacts.to_shapefile` uses).

### GeoPackage rules implemented

`application_id` 0x47504B47, `user_version` 10400; `gpkg_spatial_ref_sys` with srs_id -1, 0, 4326; `gpkg_contents` (features, ISO 8601 `last_change`, extent);
`gpkg_geometry_columns`; feature table `fid INTEGER PRIMARY KEY AUTOINCREMENT`, `geom`, one column per property. Blob: `GP`, version 0, flags (little endian,
XY envelope), srs_id, envelope `minx maxx miny maxy`, ISO WKB (Z as +1000, kept only when every position has Z).

## Contacts

`contacts_to_collection(contacts, crs="wgs84"|"utm")` gives the keys in `CONTACT_KEYS` (name, line, ping, time_utc, time_epoch, class, class2, channel,
ground_range_m, altitude_m, length_m, width_m, height_m, shadow_m, scour_m, kp, heading, stream, easting, northing, utm_zone, area, block, tags, notes, picture,
created) as numbers where numeric. `collection_to_contacts` also reads the column titles of the toolkit's own CSV / GeoJSON export ("Contact ID", "Class 1",
"Ground range (m)"...) and the old shapefile field names, so files edited in a GIS come back. Contacts are returned, not added to a book.

## Validation

`validate(fc, expected_bounds=None)` returns `Issue(level, code, message, feature)`: `nan`, `empty`, `unclosed_ring`, `zero_area`, `hole_outside`, `lat_range`,
`lon_range`, `lon_0_360`, `axis_swapped`, `antimeridian`, `dup_vertex`, `crs_unknown`, `crs_mismatch`, `utm_range`. Axis order cannot be known from numbers alone:
`axis_swapped` is certain only when a latitude passes 90 while all longitudes stay within +-90, or when `expected_bounds` (the survey area) only fits with x and y
exchanged. Self-intersecting rings are not detected.

## What was and was not verified

* Checked against the written specs read for this work: ESRI shapefile white paper (header, record, shx, polygon orientation), GeoPackage 1.4 (application id, tables,
  header flags, envelope order), GPX 1.1 XSD element order, KML 2.2 XSD element order, RFC 7946 rings and bbox.
* Checked only by writing and reading back with this module (and with the toolkit's own `contacts` exporters): dBase details beyond the header, DXF R12 layout (written
  from memory of the format, not from a spec document), WKB layout, CSV detection, the `.prj` strings, the `.cpg` / language-driver handling.
* Not verifiable here (no GDAL, QGIS, ArcGIS, AutoCAD, SonarWiz or schema validator): that any of these files opens there. Open a sample of each in QGIS before
  relying on it; DXF and the shapefile `.cpg` / UTF-8 text are the most likely to need adjustment.

## Limits

No datum shifts (GDM2000 vs WGS84), no projections but WGS84 UTM, no Z / M in shapefiles, no polygon holes in DXF, no R-tree in GeoPackage, no KML styles,
no HYPACK LNW / TGT or EIVA run-line formats (see `/home/claude/research/formats.md` section 6).
