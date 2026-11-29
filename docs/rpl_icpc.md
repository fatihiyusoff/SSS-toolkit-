# Route position list (RPL) and ICPC Recommendation 11

Status written 2026-11-29. Short version: **the text of ICPC Recommendation 11 could not be read, so
`sidescan/rpl.py` does not implement the ICPC layout.** Nothing below describes a record type, column,
unit, angle convention or event code of the standard, because none was seen. This page records what
could be verified, what is only reported second-hand, and what to check once the document is in hand.

## 1. What was verified (first hand)

Source: the ICPC "Recommendations" web page, https://www.iscpc.org/publications/recommendations/
(fetched 2026-11-29; a web page, so there are no page numbers).

* The page lists 20 recommendations. Number 11 is **"Recommended Common Format for Electronic
  Formatting of Route Position Lists", issue 4E**. No newer issue of No. 11 is listed, so 4E is the
  current edition as far as the ICPC site shows (matches the note in `research/formats.md`).
* The page gives no download link. Recommendations are "provided on request to any organisation with a
  bona fide interest" through an application form at the bottom of that page. The PDF is therefore not
  publicly fetchable, and searches for a public copy (including document-sharing sites) found none.
* The ICPC glossary page (https://iscpc.org/information/glossary-and-abbreviations/) has no entry for
  RPL, KP, SLD, as-laid or alter course. It does define datum abbreviations (WGS72, WGS84, ED50, NAD) and
  cable-operation terms (Lay, Repair, PO = pay out, PU = pick up, PLIB, Joint). These are glossary
  entries, not RPL field definitions.

## 2. What other documents say about the RPL (second-hand, paraphrased)

These were read through a page-fetching tool that returns summaries, not verbatim text, so treat the
wording as paraphrase and check the originals.

* ICPC Recommendation 2, issue 11 (3 Nov 2015; copy at fcc.report): lists "RPL Route Position List" in
  its definitions; section 2.3 asks for the RPL of the cable for at least three times the water depth on
  both sides of a proposed crossing point; section 2.2 asks to consult the Maintenance Authority for the
  most up-to-date RPLs; the notification form (Attachment 1) asks for an RPL as a coordinate listing or an
  attached file, and for "derivation of navigational data, including datums". It does not define columns,
  and KP does not appear.
* An ESCA document (escaeu.org, download Id 333; title not shown by the tool): says route position lists
  and straight line diagrams should be compiled "in accordance to the electronic format contained within
  ICPC recommendation 11"; calls the RPL the centre line of the cable corridor; distinguishes a pre-lay RPL
  (after survey and route engineering) from an as-laid RPL; says RPL and SLD feed cable manufacture,
  installation and export to vessel navigation and cable-lay computers. No fields are given.
* IHO HSSC16 report of ICPC activities (2024): ICPC was "developing a standardized cable positional
  information (RPL) Recommendation" and mentions a CODEM RPL model (.gdb/.gpkg). That is not evidence
  about the layout of No. 11 itself.

## 3. What is NOT known (not read, not guessed)

Record types; column list, widths or delimiter; coordinate notation (decimal, degrees-minutes);
whether KP is a column and how it is defined (reference point, units, decimals); the angle column
convention (alter-course angle sign, true or grid bearing); how a datum or projection is stated; the
header block; how alter-course points, cable events, landings, joints and repeaters are coded; depth
units; line endings and character set. Any statement about these in tool output or other notes that
does not cite this document is a guess.

## 4. What `sidescan/rpl.py` provides instead

A strict model and a plain layout of the toolkit's own, called `sidescan-rpl 1`
(see the module docstring): header statements, mandatory unit statements (`km`/`m`/`nm`, `m`/`ft`/`fm`),
columns found by name (KP, Latitude, Longitude, Easting, Northing, Depth, Event, Remarks), decimal or
degrees-decimal-minutes coordinates, optional UTM zone for E/N. It checks ranges, KP order and KP against
`geodesy.Route` on the header's ellipsoid, and converts to and from plain CSV, point and line lists and
GeoJSON. Its reader refuses a file whose `@layout` line is anything else, so an ICPC file is never half-read.
The event column is free text: no event vocabulary is invented.

## 5. Gaps a cable user would expect (not in the model, not invented)

Cable slack (percent or length), burial depth and burial method, cable type and section, joint and
repeater identifiers and serial numbers, landing station names as structured fields, bearing/alter-course
angle as a stored column (the module computes course changes from geometry instead), route version and
status fields, a datum transformation statement. Until the ICPC document is read these can only live in
`event` and `remarks` text.

## 6. Next steps

1. Apply for Recommendation 11 (issue 4E) through the form on the ICPC page, via the survey company.
2. Go through section 3 line by line against the document; record page numbers here.
3. Add an ICPC reader/writer on top of the same `RoutePositionList` model (the `colmap` hook in
   `read_rpl` is enough only if the layout is a plain delimited table; fixed-width records would need a
   small dedicated parser). Compare a real client RPL against the result before trusting it.
