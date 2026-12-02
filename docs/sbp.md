# Sub-bottom profiler data layer (`sidescan/segy.py`, `sidescan/sbp.py`)

GUI-free. numpy and scipy only (plus `sidescan.jsf` / `sidescan.model` for the EdgeTech adapter, and nothing
else from the package). Nothing here plots: `make_image` returns arrays.

## `sidescan.segy`: SEG-Y rev 1 reader and writer

```python
from sidescan.segy import SegyFile, SegyWriter, write_segy

with SegyFile("line1.sgy") as s:              # lazy: nothing but the 3600 header bytes is read here
    print(s.summary())                         # rev, byte order, text encoding, format, traces, truncated?
    for blk in s.iter_blocks():                # ~32 MB of file at a time (block_bytes=)
        blk.headers, blk.data, blk.n_samples   # structured headers, float32 (n, samples), NaN padded if lengths differ
    h, samples = s.trace(12345)                # random access (arithmetic if fixed length, index if variable)
    co = s.coordinates(blk.headers)            # decimal degrees (lon=x, lat=y) or metres, scalar and units applied
    s.delay_s(blk.headers); s.sample_interval_s(blk.headers); s.water_depth_m(blk.headers); s.times(blk.headers)

with SegyWriter("out.sgy", sample_interval_us=50, samples_per_trace=2000, sample_format=5) as w:
    w.write_trace(samples, x=lon, y=lat, delay_s=0.012, water_depth_m=41.5, time=epoch_s)
```

* Textual header: EBCDIC (cp037) or ASCII, detected (`text_encoding=` overrides). Extended textual headers (count
  or `((SEG: EndText))` terminated) are read and skipped over; their stanzas (e.g. the Location Data stanza that
  names the coordinate system) are returned as text but not interpreted.
* Byte order: the rev 2 constant at bytes 3297-3300 if present, else the sample format code and file size decide
  (a little-endian rev 1 file reads as format 256 big-endian, which is invalid). `byte_order=` overrides.
* Sample formats: 1 IBM float, 2 int32, 3 int16, 5 IEEE float32, 8 int8; also (rev 2) 6, 9, 10, 11, 12, 16. Codes 4,
  7, 15 raise `SegyError`.
* Fixed or variable length: the flag at 3503-3504 decides, but the file size is checked against it (a fixed flag
  with a wrong sample count falls back to the first trace header's count). Variable files are indexed on first use
  by hopping header to header (2 bytes read per trace, 12 bytes of index per trace). A flag of 0 on a file whose
  traces are all alike is read correctly, just through the index.
* Truncated file: only whole traces are returned, `truncated` is True and a warning is logged.
* Scalars: positive multiplies, negative divides, 0 is treated as 1. Coordinates: units 1 length (feet converted
  if the binary header says feet), 2 arc seconds, 3 decimal degrees, 4 packed DDDMMSS.ss. Traces with both
  coordinates 0, or a latitude/longitude out of range, are NaN. The coordinate pair (source, group or CDP) is
  auto-detected as the first non-zero one.
* Writer: big-endian, EBCDIC text with the mandatory `C39 SEG Y REV1` / `C40 END TEXTUAL HEADER` cards, revision
  1.0, fixed length flag, trace numbers from 1. Positions are stored as arc seconds with scalar -1000 (3 cm); delay
  in ms with the finest scalar that fits 16 bits; water depth in cm. Little-endian output (`byte_order="<"`) is
  possible but rev 1 does not call it conforming.

## `sidescan.sbp`: container and first-pass processing

| Name | What it does |
|---|---|
| `SbpTraces` | traces x samples float32 + per-trace sample interval, delay, time, x/y, water depth, aux arrays |
| `read_segy`, `iter_segy`, `to_segy` | SEG-Y in (range/step, size guard, or block iterator) and out |
| `read_jsf`, `iter_jsf`, `from_pings` | EdgeTech JSF sub-bottom subsystem (type 80, subsystem 0) |
| `envelope` | Hilbert envelope, mean removed |
| `tvg`, `agc` | time-varying gain (spreading exponent + dB/s, capped), sliding-RMS AGC (capped) |
| `pick_seabed` | strongest reflector with a continuity constraint (dynamic programming), sub-sample refinement, quality 0..1 |
| `twt_to_depth`, `depth_to_twt` | one constant velocity, optional reference depth; no tide, heave or SV profile |
| `make_image` | envelope, gain, AGC, common time axis, dB, 0..1: returns `SbpImage` (array, axes, extent, overlay) |

Limits to keep in mind: the pick is "strongest event, kept continuous", so it can lock onto a multiple or the direct
pulse unless `min_twt_s` / `max_twt_s` exclude them; pick long lines in blocks only if you accept that blocks are not
tied together. Depth is below the transducer unless `reference_depth_m` is given.

## What was checked against what

(a) **Checked against the SEG-Y spec text I read.** Source: "SEG Y rev 1 Data Exchange format" (SEG Technical
Standards Committee, release 1.0, May 2002; <https://data.ifremer.fr/content/download/31314/212077/file/SEGY.pdf>) and
"SEG-Y rev 2.0" (January 2017). The fetch tool returns a model summary of the PDF, not the raw bytes, so every number
below is as that summary reported it, not a verbatim copy.
- Rev 1 section 3.2/3.3 and Appendix A: layout 3200 + 400 (+ n x 3200) + traces; big-endian; little-endian "will not be
  rev 1 compatible"; section 3.4 variable trace lengths; section 4 40 x 80 card textual header, revision card mandatory,
  EBCDIC or ASCII; section 6 extended textual records, count at 3505-3506 (-1 = until `((SEG: EndText))`).
- Rev 1 section 5 Table 2: binary header byte positions 3201-3260, 3501-3506 and sample format codes 1, 2, 3, 4, 5, 8.
- Rev 1 section 7.1 Table 3: every trace header byte position used (1-232), scalar rule, units codes 1-4, the DMS
  packing rule, delay recording time 109-110 scaled by 215-216, water depth 61-68 scaled by 69-70, date and time 157-168.
- Rev 2 Table 2 / section 3.3: byte-order constant 0x01020304 at 3297-3300, extended sample count 3269-3272, extended
  float64 sample interval 3273-3280, codes 6, 7, 9, 10, 11, 12, 15, 16.
- Tests build files by hand with `struct` at those positions and check the reader and the writer against them.

(b) **Checked only by round trip with files this code wrote** (self-consistency, not vendor compatibility): every sample
format x both byte orders x fixed and variable length, EBCDIC and ASCII text, scalar choices, extended sample counts,
SEG-Y export/import of the container, the JSF adapter (against a JSF the test itself assembles using the header
positions `sidescan/jsf.py` reads), the pick on synthetic sections, memory behaviour with a 85 MB file.
- IBM float: formula (1 sign bit, 7-bit base-16 exponent with bias 64, 24-bit fraction) and the test values
  0x41100000 = 1.0 and 0xC276A000 = -118.625 are from the IBM hexadecimal floating-point description (Wikipedia). The
  summary of the SEG rev 1 Appendix E I received said "23-bit fraction"; I could not resolve that from the text and
  used the 24-bit System/360 definition, which only matters for the last bit.
- Trace header 115-116 and 117-118 are read as unsigned 16-bit (my choice, so 40000 samples or 40000 us do not go negative).

(c) **Not verifiable here (no real SBP data).**
- How any real SBP system fills the SEG-Y trace header (which coordinate pair, units, whether delay is in 109-110, whether
  milliseconds are put in a non-standard place; rev 1 has no sub-second time field, so time resolution is 1 s).
- Whether EdgeTech Discover, Knudsen, Innomar, etc. exports use IBM or IEEE floats, ASCII or EBCDIC text, either byte
  order: all are handled, none was seen.
- The coordinate reference system of projected values (Location Data stanza is not parsed).
- Rev 2 trace header extension and data trailer stanzas (a trailer after the traces would show up as stray bytes and
  set `truncated`; the traces themselves are still read).
- Real-data pick quality, TVG and AGC settings.

## EdgeTech JSF sub-bottom: can `jsf.py` read it?

Partly, and the adapter is written (`read_jsf`, `iter_jsf`, `from_pings`). `jsf.read_pings(path, subsystems=[0])` (what
the CLI `--all` option ends up calling for all subsystems) already parses message type 80 of subsystem 0 with the
same 240-byte header as side scan and labels those pings `side="sbp"`. The adapter turns them into `SbpTraces`:
delay and sample interval come from `range_start_m` and `range_step_m` divided by the speed `jsf.py` used (the speed
cancels), so the time axis is exact; position, time, altitude, sonar depth, heading, layback and ping number come along.

What the adapter cannot do without changing `jsf.py` (not touched here):
1. **Analytic data lose their phase.** For data format 1 and 9 `jsf.py` returns `hypot(real, imag)`, i.e. the envelope.
   Anything that needs the oscillating signal (spectra, deconvolution, polarity) would need `_parse_sonar` to keep
   the real part (or both parts) for subsystem 0.
2. **Start depth is taken as a delay in samples** (`start_depth x sample interval`). The EdgeTech JSF File Format
   Rev 1.8 (October 2009, <https://www.ldeo.columbia.edu/res/pi/MB-System/mbweb/formatdoc/JSF_format_Rev18.pdf>), as
   summarised by the fetch tool, calls bytes 4-7 "Starting Depth (window offset) in samples" and says nothing more
   specific for sub-bottom. Whether that offset is counted from the firing for a real SBP file is unconfirmed.
3. **Sound speed at byte 148**: that same summary lists bytes 148-155 as reserved in Rev 1.8, while `jsf.py` (written
   from Rev R) reads a float32 there and falls back to 1500 m/s. It does not affect the time axis. For depth always pass
   your own velocity.
4. Pulse parameters (chirp start/end frequency, sweep length) are kept only as the mean frequency; the sub-nanosecond
   interval fraction (protocol 0xB+) is ignored, as in `jsf.py`.
5. The position in the header is the last navigation fix, not the towed sensor position: layback and tow geometry are
   not applied (the layback value is exposed in `aux["layback_m"]`).

## Open issues and ideas

- Time resolution: SEG-Y rev 1 stores whole seconds; vendor files that keep milliseconds elsewhere are not handled.
- Parse the Location Data stanza (extended text) to name the CRS; with `geodesy.py` that gives E/N for any CRS.
- Block-wise seabed pick with overlap, and a depth pick refinement using the sonar altitude from the JSF header.
- Swell/heave filter and tide correction (a proper depth below datum) once the user wants that.
- Flatten on seabed, bandpass, spectral whitening, stacking and mute are natural next steps.
- Add a keyword to `SegyWriter` for the rev 2 trace header extension if a client needs it.

## Seabed pick guided by the recorded altitude (`--guide altitude`)

`sbp FILE.jsf --guide altitude [--guide-width M]` keeps the pick within `--guide-width` metres (default 3) of the sonar altitude recorded in
each ping, and ignores an altitude that differs from the median of its 25 neighbours by more than that (a placeholder such as 15.0 or a
spike). It is off by default.

Tried on one real line (`B4-L150`, 3623 traces): the plain pick and the altitude agreed within 0.2 m on most of the line, and differed by up
to 9 m over about 400 m where the seabed drops into a trough (two-way time 0.034 s to 0.047 s). The guided pick then follows the altitude. In a
trough the recorded altitude may be the first, off-nadir echo from the walls, which is earlier than the seabed under the sonar, so **the guide
is not the truth there**: it removes the jumps to a stronger reflector below the seabed, and it can also hold the pick above a real dip.
Which of the two is right in that stretch has not been decided; compare with multibeam bathymetry along the line.

## Distance along the line (`--track-smooth`)

The positions of a towed sonar come from a noisy fix (USBL, about one per second, repeated on every trace until the next). Adding up the raw
steps adds the jitter too: on one real line (`B4-L150`, 1008 m from end to end) the raw positions add up to 3610 m, and the profile's
horizontal axis came out 3.6 times too long. The distance is now worked out from the distinct fixes smoothed by a running median of 9 and a
Gaussian of 15 fixes (about 15 s), interpolated to every trace: 996 m on that line. The ends are padded by point reflection, so an evenly
spaced straight track is not changed. `--track-smooth N` changes the 15 (0 = the raw positions); the summary prints both lengths. Only the
distance axis changes: the positions in the pick CSV and in an exported SEG-Y are the recorded ones. A sharp turn of a line is flattened a
little by the smoothing; for a precise track use the side scan navigation filter (`navfilter`).
