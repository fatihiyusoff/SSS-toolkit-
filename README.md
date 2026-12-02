# sidescan

Python toolkit to read and process side scan sonar data from **EdgeTech JSF** and **Triton/Exail XTF** files.
Dependencies: numpy, scipy, pillow, matplotlib.

## Use

**Easiest: the window.** On Windows double-click `run_gui.bat`, or run `python -m sidescan gui`.

1. **Import.** Right-click **Sidescan File** (the top layer of the data tree) > **Import…** and pick any JSF/XTF files; no folder
   needs to be chosen (*Import all files of a folder…* is also there). Imported files load as **raw** data: a quick header scan
   (0.4 s for a 500 MB line) gives the streams, frequencies, times and the unfiltered header track, drawn as a thin grey line in the
   map. Nothing is filtered or mosaicked yet.
2. **Process (manual).** Right-click a file > **Process…**, or tick files and press **Process…** in the toolbar. The dialog has
   three tabs: *Navigation and heading*, *Bottom tracking* and *Gain*; its button processes the chosen files. Processed files turn
   **bold** in the tree and show their mosaic instead of the grey line; a raw file stays plain, a queued or running one is orange.
   **Auto-process on import** (toolbar tick box and Process menu) is an option, off by default, that processes files as soon as they
   are imported. *Frequency* chooses the high or low stream per file; *Preview pixel* is automatic unless you type a size.
3. **Layout.** Left: the **data tree** with a tick box per file (the layer shows a mixed mark when only some are ticked). Ticking
   shows a file in the map, unticking hides it; it never starts processing unless auto-process is on. Centre: the **map** (wheel =
   zoom, drag = pan, click = select, double-click or right-click = waterfall / zoom / nav QC / export / remove from the list). Right:
   **Line details** for the selected file (raw files show their header summary). Bottom: a status bar with progress and UTM
   coordinates under the cursor, plus an optional message panel. The **View** menu switches tracks, names, a UTM grid and panels.
   `Home` = zoom to all.
3. **Waterfall window:** scroll with the wheel / scrollbar / PgUp-PgDn, Ctrl+wheel = zoom, Shift+wheel = sideways, drag = pan.
   Toggles for ground/slant range and gain normalisation, a stream selector, black/white contrast, vertical stretch, and a status line
   with ping number, time, KP (when the file records it), side, range, position, heading and altitude under the cursor. The heading
   is the one the line was *processed* with (towfish compass, track course or NMEA course, smoothed if the heading and track check
   smoothed it); for a line that has not been processed it is the recorded compass. *Save view…* writes the current picture.
4. **Export full-res GeoTIFF + nav…** and **Nav QC plot** run the full-resolution command-line mosaic for the selected line into a
   `sidescan_output` folder beside the data file (the pixel size starts at what the data holds, the ping spacing along the track, e.g. 0.27 m; a finer pixel is only interpolated, so the dialog warns once before it goes ahead; "Use data resolution" sets it back); they use the same navigation,
   bottom tracking and gain settings as the window. **Settings…** opens the same three tabs without processing.

```bash
python -m sidescan info  line01.jsf                       # contents, streams, ranges, time, position
python -m sidescan waterfall line01.jsf --ground --ping-eq 31 --egn 101 -o line01.png
python -m sidescan waterfall line01.xtf --stream f400 --annotate
python -m sidescan nav line01.jsf -o line01.nav.csv
python -m sidescan navfilter line01.jsf --stream HF --offset-stbd 1.0     # filtered lat/lon CSV + QC plot
python -m sidescan mosaic line01.jsf --stream HF --pixel 0.2 --offset-stbd 1.0 --destripe 61 --nav-csv --nav-qc --float --png
```

```python
import sidescan as ss
pings = list(ss.read_pings("line01.jsf"))          # format detected from file contents
port, stbd = ss.build_waterfalls(pings, stream="sub21")
alt = ss.estimate_altitude(port, stbd)             # bottom pick
port, stbd = (ss.gain_normalize(ss.slant_to_ground(w, alt)) for w in (port, stbd))
ss.save_png(ss.to_image(ss.combine(port, stbd)), "line01.png")
```

## What is implemented

| Area | Status |
|---|---|
| JSF message 80 (formats 0, 1, 2, 9), NMEA 2002, resync, truncation | done |
| XTF file header, CHANINFO, sonar packets (any channel count), resync | done |
| Common `Ping` model (time, nav, attitude, altitude, range geometry) | done |
| Waterfall assembly, multi-stream (dual frequency), range regridding | done |
| Bottom pick, slant-to-ground (flat seabed), EGN, simple TVG | done |
| PNG / annotated figure / nav CSV | done |
| Single-line geo-referenced mosaic: UTM track, heading, optional layback, 8-bit/float GeoTIFF | done |
| Desktop window: survey explorer (folder tree with tick boxes), auto mosaics in a pan/zoom map, line details panel, waterfall pop-up, export | done; all logic and the event handling are tested headless, the tkinter widgets themselves were not run on a real display |
| Navigation filter for noisy USBL fixes (Kalman + RTS smoother, outlier rejection, transponder offset, latency, per-ping uncertainty, lat/lon CSV, QC plot) | done |
| Multi-line mosaic blending, contact picking, GUI | not started |

## Verified on real EdgeTech Discover data (one 8.9 min line: 1 JSF + low/high XTF)

* JSF side scan = subsystems 20 (125 kHz) / 21 (410 kHz), channel 0 port / 1 starboard; sub-bottom is subsystem 0.
* Every XTF sample is identical to the corresponding JSF sample (3590/3590 channel-pings each) once the
  port channel is reversed: **EdgeTech Discover XTF stores port far-range-first.** The XTF reader detects this
  from the header altitude and returns nadir-first data (override: `reversed_sides=`).
* The 2^-weighting rule and unsigned/signed handling reproduce the JSF values exactly (XTF here is bipolar/int16 but never negative).
* Sonar-reported altitude matches the seabed echo onset; `estimate_altitude` lands within ~1 m of it.
* JSF header position is the last fix before the ping and is occasionally stale versus the XTF (median 0 m, p99 1.4 m, max 14 m).

## Still unchecked / known limits

* XTF CHANINFO entries beyond the sixth (files with >6 channels) are assumed contiguous from byte 1024.
* JSF subsystems other than 0/20/21 need `--all` / `subsystems=`; XTF sound speed ~750 is treated as one-way.
* Ground-range correction is flat-seabed; near-nadir pixels are unreliable, and a periodic pattern remains at nadir.
* **Stripes** (bands across the track, repeating every ~5 s): on the test line they are strongest near nadir (~2-2.7 dB at 5-30 m ground
  range, ~0.6 dB beyond 30 m), differ between ranges, and correlate with towfish **pitch** (r about -0.5 near range, pitch std 3.6 deg)
  and only weakly with roll (r about +0.2, roll std 0.26 deg); pitch + roll + altitude together explain < 40 %. So a roll correction
  would not fix them; `--destripe` (default 61 pings for `mosaic`, window of the running median) measures each ping's level in 4 m
  range blocks, compares it with the median of the neighbouring pings and applies the difference as a smooth, range-dependent gain.
  On that line near-range stripe amplitude fell from 2.65 to 0.70 dB (stbd) while the large-scale brightness map stayed 99.7 %
  correlated and a synthetic compact target kept > 85 % of its contrast. Features that are elongated along track for longer
  than the window (61 pings is ~18 s, ~15 m at 0.8 m/s) are kept; shorter ones that fill several range blocks can be reduced,
  so compare against the raw (`--destripe 0`) when interpreting small targets.
* Mosaic positions are the fixes recorded in the ping headers, filtered, and used as the *sonar* position (layback 0). If
  your recorded position is the ship's, pass `--layback`. Heading comes from the sonar header.
* **Navigation filter** (`sidescan/nav.py`, default `--nav-method kalman`). The test line's USBL error is ~7 m (1-sigma per
  axis, a sawtooth of ramps and jumps) and is correlated over ~4-10 s (autocorrelation 0.93 / 0.80 / 0.42 / 0.10 at 1 / 2 / 5 / 10 s,
  which fits a critically damped second-order Gauss-Markov process). The filter models that error as extra states, so it is
  not mistaken for vehicle motion, estimates the noise from the data, down-weights jumps (Student-t IRLS), uses the header heading
  to constrain cross-track motion, removes `--offset-fwd/--offset-stbd` (transponder lever arm) and `--latency`, and reports a
  per-ping 1-sigma. `--nav-accel` (default 0.01) is the one tuning knob: lower = straighter, higher = follows turns.
  `--nav-csv` writes filtered lat/lon for re-import, `--nav-qc` a QC plot. `--nav-method window` keeps the old moving window.
* What is and is not proven about the nav filter: on synthetic tracks with *known truth* and ramp-and-jump error that is not the
  filter's own noise model, RMS position error was ~2.6 m versus ~3.6 m (120 s window), 4.3 m (60 s) and 5.5 m (20 s), raw 7.4 m,
  including a 40-degree turn. On the real line there is no truth: the mosaic from the filter looks like the 120 s window
  (both far better than 20 s) because the line is nearly straight. The remaining error is the part of the USBL wander that is
  slower than the model assumes; it cannot be removed without an independent reference (surface GNSS + layback, INS/DVL, or
  matching features between overlapping lines).
* **Heading** (`sidescan/heading.py`). The swath is drawn perpendicular to the heading, so a heading error turns directly into a
  position error across the swath (about 1.7 m per degree at 100 m range). On a deep, slow tow (WERRIBEE B4-L300, 1000-1250 m,
  0.87 m/s) two things were found: (1) the header heading was 11.6 degrees below the filtered track course for the whole line
  (on B4-R300, 7.1 degrees). 11.6 is close to the magnetic declination there, so the compass may be magnetic, but crab (the fish
  not pointing along its track) looks the same in one line, so the software only *reports* this number and applies nothing unless
  asked: `--heading-offset 11.6` (or `auto`, which assumes there is no crab). A reciprocal line settles it: a compass offset keeps its
  sign relative to the course, crab flips. (2) The compass has steps and spikes of 4-8 degrees that coincide with pitch excursions of
  -20 to -33 degrees. `--heading-mode filtered` (default) runs a Kalman/RTS filter on the compass with the course as a weak second
  measurement: robust to spikes, compass noise inflated by `1 + (pitch deviation / 8 deg)^2`, and `heading - course` as a slow
  state that bridges bad stretches. `--heading-smooth S` adds a low-pass if swath edges look ragged. On synthetic data in which
  compass errors were generated at the pitch events, RMS heading error fell from 1.4 to 0.4 degrees; that test assumes the
  mechanism, so it checks the code, not the assumption. On the real L300 line the filtered heading stays close to the compass (only
  1 of 1215 s was down-weighted), because the course (USBL, +/-3 degrees over minutes) cannot tell whether an 8 degree, 12 s spike is
  real yaw. The motion constraint in the nav filter now uses heading minus the estimated offset; it moves the track by < 0.5 m.
* **Cross-line check of the heading offset** (`examples/crossline_heading_check.py`, edit the two paths at the top). B4-L150 runs the same
  way as L300, 122 m to port, so L300's port swath and L150's starboard swath see the same seabed; a heading error rotates the two swaths
  in opposite directions and shows up as an along-track shift between them (about 2 m per degree). Matching 1 m, 15 m-scale texture in
  ~30 tiles, the shift was -14 to -16 m with the compass as recorded and crossed zero between +10 and +13 degrees added to it (both
  frequencies), i.e. where the independent compass-minus-course estimate (+11.7 / +8.4 degrees) puts it. So on these two lines the
  compass really is rotated by about 11 degrees (consistent with a magnetic compass; the crab is small), and it measures the average of
  the two lines' errors, not each one. Tile scatter is 5-15 m and the correlation peaks are weak (0.3), so the zero crossing is good to
  about +/-3 degrees; a constant offset, per-line `auto` and `--heading track` cannot be told apart by it.
* **Choosing the heading (Settings > Navigation and heading > "Heading source", CLI `--heading`).** *Towfish compass* (the default,
  also what `auto` picks) orients each swath by the compass in the ping headers, cleaned as described above. *Track course* ignores
  the compass completely: the heading is the direction of the Kalman-filtered track (`--heading track`), and the motion constraint
  and the transponder lever arm are computed without it. Use it when the compass is wrong. *NMEA course* is the raw course in a JSF file
  (see below). A compass whose error is a constant 10-15 degrees is a magnetic declination and only turns the swath by that much
  (it can be removed with the heading offset); a compass that is 20 degrees or more from the track, or scatters by that much, is
  reported when the line is loaded ("WARNING: the towfish compass is +33 deg from the track course ...") and in the Heading and
  track check window ("recorded heading minus track course"). The software does not switch source by itself: the track course has
  its own limit, it cannot see a fish that really points away from its track (crab), and it lags real yaw. Test: the L300 line with
  45 degrees added to every compass reading (the case of a compass that does not agree with the track) gives a sheared, smeared mosaic
  with the compass and a clean one with the track course; the track positions are the same in both.
* `--heading nmea` (JSF only) uses the course over ground that the positioning system wrote into the file's NMEA messages (RMC, else VTG),
  paired with each ping as SonarWiz does (last value held, ping time + 0.5 s; 94 % identical to the CSV's "NMEA Heading" on L300, the rest
  differ only at the instant a new message arrives). It is the course computed from consecutive USBL fixes, so at ~1 m/s it swings
  1-359 degrees; it is used as recorded and the nav motion constraint is switched off for it. Use it only to compare with `--heading track`
  (the filtered course) or the default tow fish heading.
* Fix scatter grows with depth on L300 (median 3.3 m at 1000 m, 6.0 m at 1240 m). `filter_fixes(adaptive_noise=True)` scales the noise to
  the local scatter, but on synthetic USBL with noise that doubles along the line it did not reduce the error (3.1 vs 3.0 m RMS), so it is
  off by default.
* UTM conversion is checked against meridian-arc values and scale, not against an external tool (pyproj/GDAL were not available here).
* One line at a time: no multi-line blending. Pixel values are averaged linear amplitude after gain normalization.

## Bottom tracking and gain

**Bottom tracking** (Settings > *Bottom tracking*, CLI `--bottom auto|header|fixed`, `--bottom-offset`, `--bottom-threshold`,
`--bottom-min-range`, `--bottom-onset`, `--bottom-smooth`): `auto` picks the seabed return from the data (steepest rise inside a
window around the sonar-reported altitude), `header` uses the sonar's altitude, `fixed` uses one number. The offset is added to every
pick. The altitude sets the slant-to-ground conversion.

**Gain** (Settings > *Gain*, CLI `--gain-method none|egn|agc|tvg|tvg+egn|egn+agc` and `--egn`, `--egn-limit-db`, `--agc-strength`, `--egn-robust`, `--egn-range-smooth`,
`--gain-max-db`, `--agc-window`, `--tvg-spreading`, `--tvg-absorption`). On the 410 kHz stream of L300 (ground range, after destripe):

| method | fade across range (std of the range profile, dB) | 99 % - 1 % span of the image (dB) |
|---|---|---|
| none | 13.3 | 61.9 |
| TVG only (Thorp, 20 log R) | 3.4 | 50.1 |
| AGC, 20 m | 0.4 | 31.3 |
| EGN, 301 pings | 0.9 | 37.9 |
| EGN, 301 pings, robust | 0.8 | 37.5 |
| EGN, whole line | 1.2 | 48.2 |

AGC flattens best but also squeezes the contrast the most, so use it for a quick look. EGN (empirical gain normalisation) removes
the range fade, keeps relative brightness along the track and gives neighbouring lines the same level; a shorter window follows
altitude changes on a slope, a longer one keeps more contrast. This is one line only: the numbers say how flat and how contrasty the
image is, not how well two lines match, which still has to be judged on the overlap.

**Image-quality study: long window with a limit (the default since this version).** A plain EGN window of N pings makes every
N-ping stretch average to the same grey, so real seabed differences (sand patches, rock fields, shadows) shorter than the window are
partly erased, while a whole-line gain leaves banding where the towfish height changes. The default is now a 1500-ping window (about
420 m at the 0.28 m ping spacing of the test lines) whose gain may differ from the whole-line gain by at most 6 dB (Settings > Gain >
*EGN window* and *Local gain limit*, CLI `--egn` and `--egn-limit-db`; `--egn 301 --egn-limit-db 0` reproduces the first version of
this toolkit, `--egn 0` is the whole line). The window counts pings, so for a faster tow use a proportionally smaller number.

Two tests, both on real data of block B4. (1) The one pair of lines that overlap (L150 and L300, both mosaics on one 0.5 m grid, 2 m
blocks; "relative" = std of the difference divided by the std of the two images, lower is better). (2) The SonarWiz mosaic of L150
(a GeoTIFF in Mercator, true-scale latitude 30, put on the same grid by hand): the mean tone of every 10 m of track, 40-140 m off
the track, compared with ours (corr = correlation of that series with SonarWiz; std = how much the tone varies along the track).

| EGN setting | relative disagreement L150/L300 | tone std L / R (SonarWiz 0.12 / 0.18) | corr with SonarWiz L / R | range profile std |
|---|---|---|---|---|
| 301 pings, no limit (first version) | 1.31 | 0.07 / 0.12 | 0.50 / 0.58 | 0.015 |
| 101 pings, 6 dB (default of the last version) | 1.26 | 0.04 / 0.12 | 0.56 / 0.57 | 0.018 |
| 1000 pings, 6 dB | 1.21 | 0.13 / 0.17 | 0.74 / 0.83 | 0.016 |
| **1500 pings, 6 dB (default)** | **1.18** | 0.14 / 0.20 | 0.78 / 0.88 | 0.016 |
| whole line | 1.21 | 0.17 / 0.20 | 0.88 / 0.86 | 0.020 |

Reading it: a short window (the 101 pings of the previous version) flattens the large-scale tone to about a third of what SonarWiz
shows and what the data really contain, which is why that picture looked clean but grey. Whole-line gain keeps the tone but its
range profile is the least flat. A window of 1000-1500 pings keeps the tone, keeps the range profile flat, and agrees best between
overlapping lines. The previous default (101 pings) was chosen on the overlap test only and was wrong in this respect; the
SonarWiz mosaic is what showed it. Limits: one line pair and one SonarWiz mosaic of one survey block.

**How gain works, and the order it is done in.** The usual workflow (SonarWiz, SidescanTools) is: 1) bottom track, 2) slant-range to
ground range, 3) gain, 4) nadir and stripe filters. The order matters because the gain statistics must come from seabed samples
only: water column and ring-down are dark and their length follows the altitude. The toolkit works in that order. In the slant-range
view the water column is now set to no data *before* the gain is worked out (it used to be masked afterwards); on L300 this removed
an over-boost of up to 1 dB in the first 1-2 m below the bottom return. A bad bottom pick shifts the ground-range mapping of that
ping, so check the bottom track first (Bottom tracking tab, or the bottom editor).

What the references do. *BAC* (beam angle correction) averages the amplitude per beam angle inside one file. *EGN* in SonarWiz builds
a table from all lines of one sonar (same frequency, pulse and power; a table per frequency and side) by averaging the amplitude per
range (or angle) and altitude, then divides every ping by it; it needs a lot of coverage. SidescanTools does the same per incidence
angle and ground range. Capus et al. separate the range-dependent residual of the TVG from the angle-dependent beam pattern by
resampling the pings to equal beam angles, estimate both by averaging along the track and smooth only the estimates. Anstee's
"radiosity" correction removes the consistent range trend and works best at constant altitude.

What was tested here (L150 and L300 overlap, 2 m blocks; "relative" = std of the difference divided by the std of the two
images, lower is better; the old and new rows are from the table above):

| method | relative | contrast kept (std of image, dB) | verdict |
|---|---|---|---|
| EGN window 301 (old) | 1.31 | 4.4 / 5.6 | |
| EGN window 101, limit 6 dB (previous default) | 1.26 | 4.3 / 6.1 | replaced by 1500 / 6 dB |
| EGN whole line | 1.21 | 6.6 / 8.0 | close to the best, but its range profile is less flat |
| project table by range and altitude (3 lines) | 1.32 | 6.5 / 5.4 | worse: not used |
| same table + local 6 dB | 1.35 | 4.1 / 3.8 | worse: not used |
| angle-indexed EGN | worse | stripes in the mosaic | dropped |
| EGN + AGC 20 m, half strength | 1.28 | 2.9 / 4.1 | look option |
| EGN + AGC 20 m, full strength | 1.37 | 2.0 / 2.7 | flattens too much |

Reading it: the altitude of this deep slow tow follows the seabed (14-31 m across the three lines), so a table by altitude also
learns the seabed and removes real contrast; with only 3 lines it cannot separate the two. SonarWiz warns that the table needs
extensive coverage, so it may behave better on a whole project of 20 or more lines; that has not been tested here. AGC, which
SonarWiz users often switch on together with EGN, lifts shadows and evens out each ping, so the lines do not agree better;
`egn+agc` (Settings > Gain; strength 0.5 by default, 1 = full) is there to reproduce that look, not as an improvement of the data.
Limits of the test: one overlap pair; the high-pass correlation of the two lines is about 0, which means no small-scale texture is
shared between them (navigation offsets of a few metres and different grazing angles), so the numbers only judge the coarse trends.
For the nadir, SonarWiz's "Nadir Angle 20" corresponds to 100 x tan(20 deg) = 36 % of the altitude in the Nadir settings.

**Near-nadir flattening (default on, Settings > Gain, CLI `--angle-flat 0..1`, `--angle-window`).** After the EGN, the bright area
about the track (the first tens of metres either side of nadir, where the seabed return is strongest) is flattened by *grazing angle*
instead of range: the mean level is measured per angle bin (ground range / altitude, so it follows the altitude when the fish climbs
or sinks), taken as a median over `--angle-window` pings (600), smoothed, and the excess over the level at the reference angles 3 to 7
(far from nadir, where the level is stable) is removed. The far-range level is left as it is. Research behind it: SonarWiz's EGN 2
(2023) fixed the same near-nadir problem with an angle-indexed correction, and published work (Remote Sensing 9(6):575) warns that one
profile for a whole line mixes sediment types, while a profile for every few pings over-filters; a window of a few hundred pings is the
compromise. Limits: it cannot follow an abrupt change of sediment under the track (it averages over about half the window), and a
long feature lying exactly under the track (a cable or pipeline at nadir) is partly suppressed; set `--angle-flat 0` to see the line
without it.

## Bottom track window, nadir transparency, background colours

**Bottom track** (right-click a line > *Bottom track…*, or Process menu). A pop-up waterfall in **slant range** opens, separate from the
gain settings of the Process dialog. The ribbon on top holds everything:

* *Channel*: Port, Starboard or Both. *Synchronize port and starboard* copies one side's settings to the other.
* *Algorithm*: **Steepest rise** (threshold = smallest accepted rise, dB), **Threshold detection** (first range within *threshold* dB of the
  seabed return level for *duration* samples in a row; a *larger* threshold picks *earlier*, so it defaults to 12 instead of 6) and
  **Sonar header altitude**. *Smoothing filter* smooths the pick over ping.
* *Port / Starboard settings*: Blanking (m), Duration (samples), Threshold (dB), one set per side.
* *Operations*: **Clear**, **Track All**, **Track from Ping** (re-picks from a ping number on, keeping the earlier points),
  **Offset Track** (shifts the track by a number of metres), **Undo**.
* *Bottom Points*: **Move**, **Insert**, **Remove** and **Remove in rectangle** tools (right-click on a point removes it in any tool; with the
  rectangle tool drag an area over the waterfall and every point of the chosen channel inside it goes in one step, **Undo** brings them all back;
  a plain click removes the point under it), *Auto-scroll* (the view
  follows a dragged point), **Color…** of the track line (default red; saved as a view preference).
* *Track file*: **Save** (writes `<file>.bottom.json` next to the data), **Save and reprocess line**, **Delete saved track**.
  Closing with unsaved edits asks first.

The track is a set of editable points joined by straight lines (the dense pick is simplified to the points that matter, 0.12 m tolerance).
Points are stored by **ping number**, so they still fit if the line is read again with a different ping set. Processing uses the saved
track of each line when *Use the saved bottom track* is ticked in the Process dialog (CLI: `--bottom-track auto|none`); port and
starboard are slant-to-ground corrected with **their own** track (one common ground-range grid). Lines without a saved track use the
automatic pick (Process dialog > Bottom tracking, now only the fallback).

**Nadir transparency** (right-click a line > *Nadir transparency…*; CLI `--nadir-m`, `--nadir-pct`, `--nadir-fill`). A strip about the
track, in metres or as a percent of the altitude, is made transparent after water-column removal and slant-range correction. With
*fill by interpolation* it is not left blank: each ping is filled by a straight line between the port and starboard data next to the strip.
Saved per line in the same `.bottom.json`; *apply to all ticked lines* is offered.

**Background colour** (View > *Background colour…*): one colour for the main view and every waterfall window (no-data area and rulers),
with *reset to default*. Stored in `prefs.json` in the config folder together with the track colour.

## Waterfall window: slant range, slant correction, range lines and annotation

The waterfall (toolbar *Waterfall*, right-click > *Open waterfall*) opens in **slant range as recorded**, like SonarWiz: the water column
is no data, so the nadir is a gap in the background colour, bounded by the bottom track drawn as a line (colour from the bottom-track
colour preference; the saved bottom track is used if the line has one, otherwise the automatic pick). Tick **Slant range correct**
and the data is converted to ground range: the gap closes, as in the mosaic (with a nadir transparency set, the strip is blank
or interpolated as chosen there).

Second toolbar row (and **Annotation…**, also View > *Waterfall range lines and annotation…*):

* **Range lines every N m/ft** - vertical lines from the nadir; dotted, solid or cross-hair; the interval is editable in the toolbar.
* **Annotate every N pings / seconds / metres or feet** - a horizontal line with range labels at each row and a text block with the
  fields you tick: line name, ping number, time (UTC), position (UTM XY), position (lat/lon), heading, altitude, KP, speed (from the
  positions over +-20 pings), distance along the line (from the median ping spacing). Text can have an opaque background; one colour for
  lines and text. *Draw the bottom track* turns the red line on the slant view on or off.
* Units m / ft apply to the range lines, the labels and the distance interval. The options are saved in `prefs.json` and shared by
  all waterfall windows (including the bottom track window).

Ping-interval annotation rows are the first ping at or after each multiple of the interval (e.g. 250000, 250500 for 500).
**KP** is read from the file itself: JSF message 2101 (float32 kilometres, about 2 records a second), interpolated to every ping, shown as
`KP 4242.627` (3 decimals = about 0.5 m; the float32 holds no more). XTF has no KP record, so the field is empty for XTF files. The values are
what the acquisition system wrote, so USBL noise shows as small back-and-forth steps; `python -m sidescan info` prints the KP range.

## Linked cursor (main view <-> waterfall windows)

Move the mouse over a waterfall and a **magenta cross** follows the same point on the **main view** (and in any other open waterfall that
covers it); move the mouse over the main view and the cross appears in every open waterfall at that point. The point is found through the
fish track (the processed, nav-edited track if the line has a mosaic, otherwise the smoothed ping positions): ping row + range
(slant range is converted with the bottom track) to the right or left of the heading, the same geometry the mosaic uses. Checked against
the L300 mosaic: the mosaic pixel at the mapped position correlates 0.96 with the waterfall pixel (0.13 for a 150-ping shift).
The cross hides when the point is outside the data, past the ends of the line or off-screen. Points inside the water column of a
slant-range waterfall map to the nadir.

On the main view the cross is **long: its arms run across the whole window**, so the position can be read against the map from anywhere.
**Click** in a waterfall (a drag only scrolls) and the cross on the main view jumps to that point and stays there until you move the
mouse over the map. The map keeps the zoom you set; it only moves, to centre on the point, when the point is outside the middle 80 %
of the map window you are looking at. So you can zoom the map in, scroll the waterfall to any other part of the line, click, and
the map follows to the same place at the same zoom.

## Overlap modes and swipe (map toolbar, second row)

Where lines overlap, the **Overlap** buttons decide what you see:

* **Cover-up**: the top line is 100 % opaque and hides what is below it.
* **Shine-through**: every line is drawn with the **Opacity** slider setting, so the features of all lines show through.
* **Average**: the selected line is cross-faded with the mean of the lines below it; the slider is the weight of the selected
  line (50 % with two lines = their plain average). Drag the slider to fade between the lines while you compare a feature.

"Selected line on top" raises the selected line (otherwise the order of the explorer is used). Clicking again in an overlap
selects the next line there, so a line that is hidden can still be picked (or pick it in the explorer).

**Swipe selected line**: with **Auto** (the default) just drag across the map. The selected line is hidden between the edge you are
dragging away from and the pointer (drag right = it uncovers from the left edge, drag up = from the bottom edge, and so on), so the line
below shows in that strip and follows the mouse; reverse or turn the drag and the side turns with it (a still pointer or a little jitter
keeps the side). Or fix the side to **Left, Right, Top or Bottom**, then the divider only moves along that axis. Click or drag anywhere on
the map to place the divider. The middle mouse button, or Shift+drag, pans while swipe is on.
A swipe and the measure tool both use the left mouse button, so switch the swipe off to measure.

## Measure tool (map and waterfall windows)

Tick **Measure** in the map toolbar (also View > Measure distance) or in a waterfall window's toolbar. Left-click points: a dashed
line is drawn with the length and bearing of each leg, and the status line shows the last leg and the running total. Right-click
removes the last point, Esc (or switching the tool off) clears the line. A drag still pans.

* **Map**: lengths are plane distances in UTM metres, the bearing is clockwise from grid north.
* **Waterfall**: a point is converted to the seabed first. In a slant range waterfall the range is turned into ground range with the
  bottom track (inside the water column a point is straight below the fish); the along-track coordinate is the distance along the
  fish track. A leg is reported as its length, `along` and `across` components, and its bearing on the map.
  A line drawn parallel to the track is therefore measured in true along-track metres, not in pings.

The maths is in `sidescan/measure.py` (`Ruler`, `WaterfallMeter`) and is tested without a display.

## Project folder, data handling and speed

**Without a project** (the default) the program only *links* the original JSF/XTF files: nothing is copied or converted, so the
original must stay where it is. Each time a file is used it is read again, and the bottom track (`<file>.bottom.json`) and nav edits
(`<file>.navedit.json`) are written beside it.

**With a project** (File > *Project folder…*, pick an empty folder to start one) every imported file is first converted, once,
into `<project>/data/<line>.ssd`, a lossless compressed container (`sidescan/store.py`). The original is never changed and may be
moved or archived afterwards. The bottom track, nav edits and cache of a line then sit in the project folder. Opening the project
again lists its lines. `python -m sidescan restore line.ssd` writes the original file back, bit for bit.

What the container is and is not:

* It is **lossless**, not encrypted: every byte of the original is kept (SHA-256 stored and re-checked after every conversion, and
  on every restore). Encryption would add key management and nothing else.
* It is **not much smaller**. Sonar samples are noise, so lossless coding gives about 1.8 x: the real 499 MB L300 JSF became
  272 MB (level 3, 8 s including the check). A *much* smaller file is only possible by throwing information away (for example
  storing 5-6 bits per sample), and then it is no longer the original data; that mode is not offered.
* Reading it is slower than reading the original (2.2 s against 0.4 s for the 16 000 pings of that line), which the cache below
  more than pays back.

**Why loading was slow, and the fix.** Reading the file was never the problem: 16 352 pings read in about a second. The 13 s of a
waterfall load, and the 13 s of processing a line for the map, is the processing (bottom pick, gain normalisation, stripe removal,
slant-range correction, image), and it was repeated every time. Now:

* the **result** is kept on disk (`sidescan/cache.py`; in the project's `cache` folder, else in `~/.sidescan_toolkit/cache`). The same view
  of the same file with the same settings, bottom track and nav edits opens at once (measured on the real line: waterfall 8.8 s first
  time, 0.00 s afterwards; map line 13.6 s, then 0.01 s). A cached waterfall is memory-mapped, so only what is on screen is read.
  A change of the file, a setting that matters, or a saved bottom track / nav edit is a cache miss, never a stale picture.
  Each cached waterfall view of that line takes about 110 MB and a processed line about 46 MB; the cache keeps to 6 GB by removing
  the least recently used entries. File > *Clear processing cache* empties it.
* the first, uncached load is also faster: the port and starboard sides are processed on two threads (13.3 s -> 9.6 s on two
  cores, identical output; `SIDESCAN_THREADS=1` turns it off).


## Fish pitch and the "folded" look (Settings > Navigation > Pitch correction, CLI `--pitch off|auto|on`, **off by default**)

A side-scan fan beam is perpendicular to the body of the fish, so when the fish is pitched the ensonified line is not abeam of the
fish but `altitude x tan(pitch)` ahead of or behind it. On the L300 line (deep slow tow) the pitch swings from -7 to -33 deg around the
rock outcrop: footprints move 2-9 m (up to 14 m) along the track, and in 19 % of ping pairs the shift changes by more than the ping
spacing, so successive pings land out of order and the mosaic looks folded. Roll (std 0.26 deg) is steady. The heading is the smaller
part: a heading change of 0.14 deg per ping moves the swath edge 100 m out by 0.24 m, as much as the fish moves between two pings, so
the heading jitter does fold the far swath a little (see the next section, which separates the causes ping by ping). The correction moves every ping along the heading by that shift. `auto` first tests
the sign and size on the data themselves: pings a few steps apart see the same texture if their footprints are close, so the match
must fall with the separation computed with the shift. For L300 the rank correlation of match against separation is -0.09 without
the shift, -0.37 with it and +0.29 with the opposite sign; `auto` applies the shift only if it clearly beats both (a file with the
other pitch sign convention is left alone). `off` (the default) leaves the ping positions as recorded, `on` forces the correction.

What it does not fix: where the fish passes over a tall target (the L300 mound is about 14 m high, the bottom pick jumps from
10 m to 25 m within 8 pings) the flat-seabed slant-to-ground conversion is wrong for that stretch and the mosaic keeps straight,
ping-aligned edges. Edit the bottom track across such a stretch (Bottom tracking window) or judge the target on a crossing line.
The compass of this survey is also 11.6 deg off the course made good, which matches the magnetic declination at 120 W; set
*Heading offset* to 11.6 if the positions are true (the offset rotates the two swaths in opposite directions, but it did not cause the fold).

## Properties panel (right of the map) and the import window

The panel at the right of the main window has four tabs, for the selected line:

* **General**: the line details (file, times, speed, navigation, heading source and heading minus course, coverage, UTM range) and
  the buttons for the waterfall, the navigation QC plot and the export.
* **Gain**: the gain entries (method, EGN window and local limit, near-nadir flattening, ping equalisation, destripe, maximum boost).
  They are the same values as Settings > Gain. **Apply to selected line** (or **all ticked lines**) reprocesses; a line that was
  processed before with the same values opens from the cache. Gain is part of the processing, so it is not changed live like colour.
* **Acoustic file**: the format, size and duration of the file and, for each stream, frequency, ping count, range and ping rate; the
  stream used is marked.
* **Display**: the colour scale, live. Palette, smooth / invert, the colour range (auto each line, auto common, manual), **Black**
  and **White** sliders in dB, gamma, **Fit 1-99 %**, **Full**, **Reset** and the histogram. Every change shows at once in the map and
  in every open waterfall window; the scale is stored when you let go of a slider. In the waterfall window the black / white
  sliders work the other way round: they set the manual range here.

The waterfall and the map take their dB from different images (the waterfall is the line's own ground-range waterfall, the map is the
mosaic). On the L300 line their 1-99 % ranges agree within about 2 dB (-33.0 to 12.3 against -31.2 to 9.8), so the same manual range
gives nearly the same picture, not an identical one.

**Import window.** *File > Import side scan files…* (or *Import all files of a folder…*) asks, after the files are chosen, for the
channel (frequency), the heading source (auto / towfish compass / track course / NMEA course), the position source (ping header /
NMEA position, GGA or RMC sentences inside a JSF file) and whether to process the files straight away. They are the same settings as in
Settings…, so they can be changed later; *File > Show the import options window* turns the window off. Command line: `--heading`
and `--position`; the export and merge buttons of the window pass the same choices on.

## Heading and track check (Process > "Heading and track check…", View > "Swath edges and heading arrows", CLI `navcheck`)

A navigation-editor style check, for deciding whether a folded or ragged mosaic comes from the heading, the positions or the pitch.

* **Main map, View > Swath edges and heading arrows:** the outer swath edge of every processed line is drawn in blue with a small
  triangle every ~34 px, **red on the port edge and green on the starboard edge**, each pointing the way the heading says the fish faces.
  A kink in the edge, or a triangle that does not point along the line, is a heading error.
* **Heading and track check window** (selected, processed line): the track with a line across the swath for every ping, the raw position
  fixes (grey), the same red/green arrows and the heading against the record number underneath: header heading (dots), heading used (red)
  and the course of the smoothed track (green; the gap to the heading is the compass offset, 11.6 deg on L300). Click the track or the
  heading plot to pick a ping (magenta); wheel zooms and drag pans the track view. Orange dots/ticks mark ping pairs that fold.
* **Smoothing**, as in a navigation editor: *Heading filter* and *Track filter* each with a size in **records or seconds**, **Less / More**
  (half / double), and **Trimmed** with a trim factor 0..1 (0 = mean, 1 = median, in between = trimmed mean) that cuts single wild
  values. Headings are averaged as angles (no trouble across 359 -> 1). The series is mirrored through its end points, so the first and last
  half window are smoothed like the rest and a moving track is not pulled inward at the ends (a plain window average moved the ends of L300 by up to 8.7 m). **Apply** previews it, **Save and rebuild the mosaic** writes
  `<file>.navsmooth.json`, re-renders the mosaic from the cached pings (no file reading; bottom track and gain do not depend on the navigation) with the smoothed track and heading, then the pitch shift and any manual edits, and logs how far it moved the track and the swath edges (the window shows the edges before smoothing as an orange line). Smoothing an already-steady heading and track changes little: on L300 the median change is 0.06 m for the track and 0.2 deg for the heading, so little is visible when the whole line is on screen; zoom in or use the swath arrows. The file is picked up automatically by the mosaic, merge and viewer commands (`--nav-smooth none` ignores it). The smoothing is applied on top of
  the filtered heading and track and *before* the pitch shift, and it is part of the result-cache key.
* **Fold report:** for each ping pair the along-track step of the swath edge at the chosen range (default 100 m) is the sum of the fish's
  own step, the swing of the edge from the heading change and the change of the pitch shift; the pair folds when the sum is negative on
  either side (more than a tenth of the ping spacing backwards), and the most negative part names the cause.
* **CLI:** `python -m sidescan navcheck FILE [--head-filter N --head-unit records|seconds --head-trim T --track-filter N ...] [--write]`
  prints the heading statistics, a sweep over filter sizes and the folded stretches by cause; `--write` saves the smoothing.

L300, 4087 ping pairs, edge at 100 m (heading 101 records trimmed 0.5, track 101 records, i.e. about 30 s; counts after the end-mirroring below):

| | folded pairs | by cause |
|---|---|---|
| no smoothing, pitch correction on | 645 | heading 155, pitch 490 |
| smoothed, pitch correction on | 364 | heading 8, pitch 356 |
| no smoothing, pitch correction off | 114 | heading 114 |
| smoothed, pitch correction off | 4 | heading 4 |

So smoothing removes the heading part almost completely, but the pitch part stays, and it is the pitch correction itself that makes
the footprints cross. In the rendered mosaic (L300 mound, against SonarWiz) the pitch-off and smoothed versions are the cleanest; with
the pitch correction on, a straight ping-aligned edge remains at the mound. That edge is also there without smoothing and it comes
from the bottom pick jumping over the mound (previous section), not from the heading. A pitch shift that is forced back into ping
order (isotonic regression of the footprint positions) was tried and dropped: it gave more folds without smoothing (742 against 645)
and fewer with it (247 against 407), so it is not clearly better.

What this is not: SonarWiz's own navigation file has a different, noisy raw heading (the NMEA course, standard deviation 70 deg in
this file's NMEA messages), which is why its heading needs smoothing; the heading in the sonar ping headers used here is steady
(spread 2.6 deg, largest step 1.4 deg) and is already fused with the course. Pitch correction `off` gives the SonarWiz look but puts
the pings 2-9 m off along the track where the pitch swings (the texture test above prefers the correction).
The check window itself has been run only against a stub toolkit and rendered headless; it has not been opened in a real tkinter window.

## Colour scale and palettes (map toolbar: Palette box and "Colour scale…", also View menu)

The map shows backscatter through a colour palette. Pick one in the **Palette** box for a quick change, or open
**Colour scale…** for the full control:

- **Palette**: 14 built-in palettes (Grey, Sepia, Amber, Phosphor, Ocean, Ember, Spectrum, Terrain, Ice, Twilight, Copper,
  Seabed, Contrast, Diverge), **Smooth** (continuous) or banded, **Invert**.
- **Edit palette…**: change the colours of a palette (add, remove, move colour stops, pick any colour). A built-in palette is
  copied under a new name; your own palettes are saved in `~/.sidescan_toolkit/palettes.json` (folder can be changed with the
  environment variable `SIDESCAN_CONFIG_DIR`) and can be deleted again.
- **Colour range** (in dB of the processed backscatter): *Auto - each line* (default, the same picture as before),
  *Auto - all visible lines (common)* (the same dB gets the same colour on every line, so a bright line stays bright when
  you compare it with its neighbour), or *Manual* (type Min/Max). **Scale to data (1-99 %)** and **Full range** fill the boxes.
- **Gamma**: above 1 brightens, below 1 darkens, without changing the range.
- The preview shows the histogram of the ticked lines, the range markers and the gamma curve; changes are shown live on the map
  and **Cancel** puts back the old scale. The last scale is remembered for the next session.
- The waterfall windows share this scale: their palette, black / white and gamma follow it (see the Display tab below), and
  moving black / white in a waterfall changes the map's range in the same way. The bottom track window keeps its own display
  gain, because it shows raw data in slant range.

Because every line now keeps 16-bit levels (not only an 8-bit picture), changing palette or range does not re-render anything.
The palette only changes how the map and waterfall are *drawn*: GeoTIFF/PNG exports from the command line are unchanged (grey).

## Merge lines into one mosaic (Process > "Merge ticked lines into one mosaic…", or `python -m sidescan merge`)

Writes one georeferenced GeoTIFF (UTM, 8-bit grey, 0 = no data) from several lines, like a survey-block mosaic:

- every line is processed with the window's navigation, bottom-tracking and gain settings (and its `.navedit.json`
  manual nav edits, if any) on one common pixel grid, so nothing is resampled when they are put together;
- **weights**: data near the track count more than the far end of the swath; the nadir strip (default first 10 m) and the
  swath/line edges fade out, so a line's nadir gap is filled from the neighbouring line;
- **Match gain** (default on): one dB offset per line is solved from the overlaps (median of the difference, capped at 6 dB)
  so the same seabed has the same brightness on both lines. The offsets and the measured overlap differences are printed;
- **Seams** (`--sharpness`, slider in the window): 1 = feather everything over the whole overlap (hides gain steps, but a
  feature that is not registered perfectly between the lines shows twice); the default 3 takes most of an overlap from the
  nearer line with a soft seam; 8 = nearly a hard seam (crisp features, visible step if the gain differs);
- **picture**: `--clip LO HI` (percentiles that become black/white, default 1 99; `0.05 99.5` keeps shadows grey for a softer,
  SonarWiz-like look) or `--range MIN_DB MAX_DB`, `--gamma`, `--invert`; `--palette NAME` also writes `<prefix>.rgba.tif`
  (palette-coloured RGBA, transparent where there is no data); `--float` also writes the linear amplitude as float32.

```
python -m sidescan merge L150.jsf L300.jsf R300.jsf -o out/b4 --stream sub21 --pixel 0.5 --png
```

The merge only blends what the navigation gives it: if the same feature is at two positions on two lines, the merged picture
shows it at both (feathered) or at the nearer line's position (sharp). Fix that with the nav editor first, then merge.

**Several lines at once (`mosaic` with more than one file)**: `mosaic` also takes a list of lines (or a wildcard such as `"D:\lines\*.jsf"`;
the program expands it itself, because the Windows command prompt does not) and makes one mosaic per line, the same files as running
them one by one. Each line runs in its own process, several at the same time, so the Python parts that do not use all the cores on a
single line (reading, gain, navigation) overlap too. `-o` is then the output folder (default: next to each file; two lines with the
same name going to one folder are refused before anything runs). `--workers` is the whole CPU budget and `--jobs N` how many lines
share it: the default is half the budget, at most 2, so `--workers auto` on 12 cores runs 2 lines with 6 tile threads each (one real line at 0.1 m with
`--fast-gain` peaked at 3.4 GB, so more lines at once can run a 16 GB PC out of memory: raise `--jobs` only after watching the memory); `--jobs 1`
runs the lines one after the other (and is the way to get a `--profile` of every line: the table of a parallel run only times the
whole batch). One line that fails is reported at the end and does not stop the others. Every line in a batch needs its own memory, so
if the PC starts swapping, lower `--jobs`. Not yet timed on real lines.

```
python -m sidescan --workers auto --engine numba mosaic "C:\SSS Kits\data\*.jsf" -o out --stream HF --pixel 0.1 --fast-gain
```

**Big blocks (`--tiled`)**: the old merge keeps every line, its weights and the result as whole pictures in memory and refuses a
block over 300 million pixels (about 75 km² at 0.5 m, less for diagonal lines, because the box around a diagonal line is mostly empty).
`--tiled yes` builds each line tile by tile (only tiles that hold data), works out the weights, the gain matching and the blending one
tile at a time, and writes the GeoTIFFs tile by tile, so memory stays flat and there is no size limit. The default, `--tiled auto`,
does this for several lines at 0.5 m or finer; `--tiled no` is the old dense merge. The result is the same picture: on the two B4 test
lines (L150 + L300, 0.5 m) the gains, coverage and the 8-bit GeoTIFF are identical to the dense merge (the float file differs only at
float32 rounding, at most 5e-7 relative). `--fast-gain`, `--workers` and `--engine` work as in `mosaic`; `--profile` shows the time
of each line (load, navigation, mosaic) and of the merge itself (weights, gain matching, blending).

```
python -m sidescan --workers auto --engine numba --profile merge L1.jsf L2.jsf L3.jsf -o out/block --stream HF --pixel 0.5 --fast-gain
```

Measured here (2 cores, synthetic lines, not your data): 9 lines of 10 km x 250 m at 0.5 m merged in 34 s with 841 MB peak. Reading
and conditioning each line is the long part (see the profile), and it is done one line after the other.

## Manual nav editor (feature matching between lines), in the main map

Select a processed line, then press **Edit nav of selected line** (or right-click > Edit navigation). An edit bar appears and the nav line
(yellow, with time ticks) is drawn on the map over all the ticked lines, so overlap modes and swipe work while you edit.

1. **Pick segment** (key 1): click two points on the nav line. They are the *anchors*; the line is never moved outside them.
2. **Add vertex** (key 2): click on the line between the anchors.
3. **Move** (key 3, or just drag any vertex in any mode): drag the vertex. The nav between the anchors bends smoothly
   (monotone cubic, no overshoot) and every ping in between moves with it, so the whole swath follows. Right-click a vertex
   to delete it. Undo = Ctrl+Z, Save = Ctrl+S. The original track is drawn in red where it was moved.
4. **Heading** (key 4): click a vertex to select it and a magenta arrow appears there (the red thin line is the filtered heading).
   Drag the tip of the arrow to turn the swath at that vertex. The heading change is blended to zero at the two anchors, like the
   position shift, and turns each ping's swath about the fish position.

**Done** asks whether to save unsaved changes, **Discard** drops them. Edits are stored next to the data as
`<file>.navedit.json` (anchor times plus east/north shift in metres and heading change in degrees at each vertex). They are applied by the viewer, the exports
and the command line (`--nav-edit auto` is the default, `--nav-edit none` ignores them, `--nav-edit FILE` uses another file),
after the nav and heading filters, so the filters can be changed without losing the edits. Re-rendering a line after an edit
takes a fraction of a second (about 0.13 s on L300 at 1 m).

The picking, dragging, swipe and mode logic is in `sidescan/editor.py` (`MapController`) and is tested without a display.
**The tkinter widgets themselves (`App` in `gui.py`) have been driven only by a stub toolkit in the sandbox, not on a real screen.**

## External navigation file (position source "navigation file", CLI `--position file`)

Use a navigation log instead of the positions in the ping headers (for example the USBL fish track from the survey software). Pick
*Navigation file* as the position source in the import window or Settings, choose the file, or on the command line
`--position file --nav-file USBL.csv`. Several files can be given separated by `;`, or a folder.

* Formats: CSV / text with or without a header row, NMEA text (`$GGA`, `$RMC`), lat/lon as decimal degrees, `DD MM.mmm` or with
  N/S/E/W; or UTM with `--nav-crs "utm 50N"`. If the columns are not recognised, say which they are:
  `--nav-columns "time=1,lat=3,lon=4"` (1-based).
* Time is either a full date-time (ISO, epoch) or a time of day; a time of day is matched to the date of the pings (midnight rollover
  handled). `--nav-offset` shifts the log in seconds (log time + offset = ping time).
* The last fix at or before each ping is used; a log that covers under half of the pings is refused. The navigation-file name, size and
  time are part of the cache key, so editing the file reprocesses the line.
* Checked on the real B4 L300 line; the formats are covered by synthetic tests.

## Contacts (Contacts menu, CLI `contacts`)

*View > Smooth image when zoomed in* (on by default) interpolates the mosaic and the waterfalls when one cell is larger than a screen pixel, instead of drawing hard squares; the cell size itself is the Preview pixel box on the toolbar (blank = auto, 0.25-0.4 m for most lines (see *Quick-look pixel on long lines*); a smaller number shows more detail).

In a waterfall window tick **Contact** and click the object: the **contact editor** opens (also from the Contact Manager: *Edit*).

**Picture (left).** A 120 m patch of the waterfall around the click, always in ground range (a slant-range waterfall is corrected with the
bottom track of each ping), shown with a graduated scale frame (or, with the frame off, a scale bar). Wheel = zoom at the pointer, drag with *Pan* (or the right /
middle button) = move, *Zoom in/out*, *Reset view*. *Show measurements* (**off by default**) shows all the drawn lines at once, here and in the saved picture; with it off only the line of the tool in use is on the picture, so a finished length is gone when you pick *Width* or *Shadow* (the values stay in the entries). *Invert*, *Equalise*, *Auto stretch*, *Match waterfall* (back to the black / white / gamma / invert the waterfall had when the contact was picked); black / white / gamma, palette,
frame, **contact ID label**, **ring** and its **colour** are on the **Picture** tab. The pointer reads out across / along offset, ground and slant
range, ping, X / Y and lat / lon.

**Moving the target.** If the click missed the object, pick **Move target** (shown when the line's track is available) and click or drag the ring
to the object, or nudge it with the arrow keys (one picture pixel); *Reset target* puts it back, and the original pick stays marked with a small cross.
The scale frame, the readout below the picture and the read-only Attributes (ground range, ping, lat / lon, X / Y) follow the target. On **OK** the contact
moves: its ground range changes by the across offset, its ping time moves along the track by the along offset (so it keeps following the track when the
navigation changes), and the stored capture, view and measurements are re-expressed from the new position. Not changed: the KP and the fish altitude
of the first pick; the ping number moves by the along offset / ping spacing, which assumes consecutive pings.

**Measuring.** Pick *Length*, *Width* or *Shadow* and drag a line on the object; the values go into the entries. The height comes from the
shadow, `H = S*h/(R+S)`: `S` shadow length along the seabed, `h` fish altitude, `R` ground range to the near end of the shadow (the base
of the object); thin vertical object on a flat seabed, the same geometry Triton documents. The working is shown under the entry. Type a
height and it is left alone. A bare click on the picture removes that measurement. The line lengths are metres on the seabed, so zooming
does not change them. Not verified against SonarWiz: its height formula is not published (its 7.03.05 notes only mention a "new method").

**Details / Attributes tabs.** Contact ID (a suggestion from the naming rules, can be typed over), Class 1, Class 2, length, width, height, shadow, scour depth, area, block, tags, comments; read-only: source
file, channel (port / starboard), stream, ping, time, ground range, altitude, KP, track heading, lat / lon (decimal and DMS), X / Y, UTM zone.
When editing from the list, *Save, previous* / *Save, next* step through the contacts.

**On the map and the waterfalls.** The contacts are drawn on the map and on every open waterfall of their line (also the other frequency, by ping time and ground range;
on a slant-range window at the slant range) with the same symbol, colour and ID, the *Display* / *Draw Label* / *Draw Symbol* flags of the Contact Manager and
*Contacts > Show contacts on the map and the waterfalls*; picking, editing, moving, deleting or changing a flag redraws both. The **ID position** (right, left,
top or bottom of the target) is set for all in Contact Preferences > Contact display and per contact by clicking its *ID Position* cell in the Contact Manager
(the heading cycles all). A click on a contact on the map or on a waterfall selects it, shows its details in the **Contact** tab of the right-hand panel
(with *Edit contact…* and *Go to contact on the map*) and rings it everywhere; a double-click on the map opens its editor.

**Picking from the map.** Tick **Pick contact** (second toolbar row, or *Contacts > Pick a contact on the map*) and click the object on a line. That line's
waterfall opens (or comes forward, if it is already open) centred on the clicked point, marked with an orange cross, at about 60 m across the window; a waterfall
that is already zoomed in keeps its zoom and only moves. The *Contact* tool of that window is switched on, so the next click in the waterfall picks the target and
opens the contact form as usual (untick *Contact* there to look around first). The orange mark goes at the next click, and the point is also marked on the map.
Where lines overlap, the selected line is used if it is under the pointer, otherwise the topmost; an unprocessed file is found by its track. The tool stays on for
the next pick, is switched off by *Measure* and by navigation editing (and the other way round), and a double-click does nothing while it is on. A point outside the
data of the line (before the first ping, after the last, beyond the range) leaves the view where it is and says so in the status line.

**Stored and used in the exports.** The capture, the view and the measurements are stored with the contact (`<file>.contacts/C001.cap.npz`),
so the picture can be changed again later; clicking **OK** saves the details and the picture (no separate save); the picture (`C001.png`) is what the CSV link, the KML and the PDF report use. CSV columns:
name, line, ping, time, class, channel, ground range, lat, lon, easting, northing, zone, length, width, height, shadow, altitude, tags, notes,
stream, kp, source file, picture, class2, area, block, scour, heading. Contacts made before the editor existed open without a picture
(details still editable).

* Stored beside each line (`<file>.contacts.json`, pictures in `<file>.contacts/`); they come back when the file is imported again.
* Markers on the map, with the symbol and colour set in the preferences. **Contacts > Contact Manager** lists them: check boxes
  **Display**, **Rotate Label**, **Draw Label**, **Draw Symbol** per contact (click the column heading to set all at once), and columns Contact
  ID, Class 1 / 2, the combined **L x W x H (m)** dimension, Length, Width, Height, X, Y, lat / lon, line, source file, ping, side, range, notes; edit, delete, show on map, **Update
  positions from the current tracks** after the navigation was edited or smoothed (the contact keeps its ping time and range).
* **Contacts > Contact Preferences and Settings**: *Contact ID* (default C001; user specified root name + start # + increment + leading zeros;
  prompt at capture time; NOAA `ddd-HHMMSS` + P / S; optional substitution of Class 1 for the root), *Contact display* (symbol: Hollow /
  Solid Circle, Box, Circle Dot, Box Dot, Circle Cross, Box Cross, Cross Hair, Large Circle; colour; transparent labels; labels for new
  contacts) and *Contact output format*: choose the fields, arrange their order, save the arrangement as a named **template**. The current
  template sets the columns of the CSV and GeoJSON exports and of the PDF summary table, and **the headings are the field names of the dialog**
  ("Contact ID", "X (Easting)", "Length (m)", "Class 1", "Comments", ...; the GeoJSON properties use them too). **Measurement values** (length, width,
  height, dimensions, shadow, scour) are written with **1 or 2 decimal places**, set at the bottom of *Contact output format* (default 2; positions,
  KP and altitude are not measurements and keep their own places); it applies to the CSV, GeoJSON, KML and the PDF. The shapefile keeps its fixed
  short field names (a .dbf field name is limited to 10 characters). Command line: `contacts --template NAME` or
  `--columns name,class,easting,northing,length_m,width_m,height_m` (keys as listed above; the headings in the file are still the dialog names) and
  `--decimals 1|2` (default: the saved setting). Preferences are kept in `contactprefs.json` in the settings folder.
* Export: CSV, GeoJSON, KML, Shapefile (points, WGS84) and a **PDF report** (table + one block per contact with its picture).
  Command line: `python -m sidescan contacts L1.jsf L2.jsf --format pdf -o report.pdf --title "Route survey"`.

## Trim, split and join lines (Process menu, CLI `trim`, `split`, `join`)

* **Trim** hides pings without touching the file: the ranges to keep are saved as `<file>.trim.json` and the viewer, waterfall,
  mosaic, contacts and the CLI then see only those pings (the cache notices the change). *Process > Trim / split selected line…*:
  type a start and end (ping number or `HH:MM:SS` UTC), or take them from the open waterfall (**Use waterfall view**); **Keep this
  range**, **Cut this range out** (a turn, a dropout; several cuts are fine) or **Remove trim**. The line is processed again;
  reopen its waterfall windows. CLI: `trim L1.jsf --keep 1200-5400`, `--cut 3000-3100`, `--clear`; `info` mentions a trim.
  Ranges are ping numbers: this assumes the subsystems are numbered together, which holds for the Edgetech files tested (the 300 and
  600 kHz pings of the L300 line carry the same numbers).
* **Split** writes new files: `trim`'s `split L1.jsf --at 249000 251000` (pings or times) gives `L1_part1.jsf`, `_part2`, ... beside the
  file (or in `-o DIR`) and the GUI adds them to the list. The messages are copied unchanged (pings of all subsystems, NMEA, attitude,
  KP); messages without a ping number follow the ping before them.
* **Join** is the other way round, for acquisition software that splits files by size or time: *Process > Join ticked files…* (tick the
  parts, or select one part and the others in its folder with a name like `L300.001.jsf`, `L300.002.jsf` / `_part1` are found) or
  `join L300.001.jsf L300.002.jsf -o L300.jsf`, `join FOLDER --auto` (finds each group by name and writes `<name>_joined.jsf`). The parts
  are joined in the order of their ping times whatever the order given, nothing is renumbered or dropped, and the report says if ping
  numbers jump, there is a time gap or the parts overlap. The parts stay as they are. Joining the split of a line gives the original back
  byte for byte (JSF and XTF, also checked on the real L300 file: 4088 pings, three parts, `cmp` identical).

## Exporting a mosaic: colours like the map, background, crop, bit depth, folder (File > Export selected line…, Process > Merge…, CLI `mosaic` / `merge`)

The earlier export wrote a grey 8-bit picture scaled on its own 1-99 % range, so it never looked like the map (which has a palette, a
manual or common colour range, a gamma and a background colour). Both export dialogs now have an **Output picture** section:

* **Colours**: *Same as the map view* (default) uses the map's palette, smooth/banded, invert, gamma and the colour range the map shows
  right now (the manual range, or the auto range of the line / of all ticked lines). *Own settings* takes a palette, black / white
  percentiles and a gamma. The range is worked out on the whole mosaic *before* any crop, so cropping does not change the tone.
* **Colour resolution**: 8-bit (grey, or palette-indexed with the colour table inside the file), 16-bit grey (65 534 levels), 24-bit RGB,
  32-bit RGBA, or 32-bit float (linear amplitude data, not colour).
* **Background** and **Transparent**: the colour of the no-data area (default: the map background; *Same as the map* resets it). Transparent
  gives alpha 0 there in 32-bit and marks the no-data value in 8-bit / 16-bit / float. A 24-bit picture has no alpha, so the box is off
  for it. 8-bit grey on a black background is the old file, byte for byte.
* **Export only this area**: *Draw on the map* (drag a rectangle; Escape cancels), *Use the map view*, or type West / South / East / North
  in UTM metres. The part is cut on whole pixels, so the grid stays aligned and the GeoTIFF is georeferenced to the cut corner.
* **Save in folder** and **File name**: Browse for any folder (the default is `sidescan_output` next to the data); the last folder is
  kept for the session. A PNG of the same picture is written too and shown afterwards.

Command line (same options on `mosaic` and `merge`): `--depth {8,16,24,32,float}`, `--palette NAME` (with `--depth` it paints the main
file; without it the earlier extra `.rgba.tif` is still written), `--range MIN_DB MAX_DB`, `--gamma`, `--banded`, `--invert`,
`--background "#rrggbb"`, `--transparent`, `--crop WEST SOUTH EAST NORTH`, `-o PREFIX` (any folder).
Example: `python -m sidescan mosaic L300.jsf -o D:/out/L300 --depth 32 --palette Amber --range -35 -5 --transparent --crop 741500 3649300 741900 3649700`.
Checked on the real L300 line (32-bit transparent, Amber, composited on the map colour) and in tests: the 24-bit colours agree with the
map's own level-to-colour rule within the 16-bit quantisation. The crop area is in the zone of the mosaic; with lines in several UTM
zones the GUI passes the map's zone.

## Tests

`python -m pytest` (498 tests: round-trip of both formats, XTF port reversal, resync/truncation, bottom pick, ground-range geometry, gain, UTM and its inverse, nav filter against known truth, lever arm, latency, outliers, mosaic geometry, GeoTIFF tags, CLI, bottom tracking and its editor, nadir transparency, slant-range waterfall, range lines and annotation, the measure tool, the four-side swipe, the lossless container and the result cache, the navigation file, contacts and their exports, trim, split and join, the export picture options, the contact picture and editor, contact naming, preferences and templates, the Contact Manager, smooth drawing, the faster line loading, the File Manager, the tiled quick-look, contacts on the waterfall, moving a contact target, the ID position, picking a contact from the map, the LF / HF names, streaming ingest and chunked conditioning, GeoTIFFs written tile by tile, the `--profile` table, the compiled-loop engine against the NumPy one, tiles built in parallel).
`demo/` holds generated sample files and output images.

## Where the time goes (`--profile`)

```
python -m sidescan --profile mosaic LINE.jsf --stream HF --pixel 0.1
```

The switch goes before the command. After the run it prints, and saves to `sidescan_profile.txt` in the current folder, a table of the
stages (read and parse, waterfalls, gain conditioning, navigation track, build mosaic, write), their seconds, their share of the run
and the process's peak memory, with the machine facts (cores, Python, NumPy) needed to read it. The gain conditioning is split into its steps (indented lines: bottom
pick, slant to ground, ping equalise, destripe, EGN, angle flatten, nadir). `--profile-detail` adds the 30 slowest
functions (Python's cProfile; the run is somewhat slower). Send the text file to compare machines or to see what to speed up next.
It works for the other commands too, but only `mosaic` marks its stages so far; the others show the total and the functions.

The mosaic scatter step now does its coordinate arithmetic in place (no extra float64 arrays): about 10 % faster in that stage on the
sandbox's L300 line, with a byte-identical GeoTIFF.

## Compiled inner loop (`--engine numba`, optional)

The mosaic's hot step (putting every sample into its grid cell) has a second implementation, `sidescan/kernels.py`, that handles one
sample at a time instead of building large temporary arrays, and that numba can compile. It is off by default.

```
pip install numba                      # optional, not in requirements.txt
python -m sidescan --engine numba --profile mosaic LINE.jsf --stream HF --pixel 0.1 -o with_numba
python -m sidescan --engine numpy --profile mosaic LINE.jsf --stream HF --pixel 0.1 -o with_numpy
```

`--engine auto` uses numba when it is installed and numpy otherwise (also `SIDESCAN_ENGINE=numba` in the environment). The loop is
written to give **the same numbers** as the NumPy code: the tests run it as plain Python and compare the float32 grid bit for bit
(whole grid and a pruned tile window); the first time, run both commands above and compare the two `.tif` files (`fc /b` in Windows cmd,
or a file hash). If the compiled loop fails to compile, the build warns once and carries on with NumPy. The first call of a compiled run
pays a compile time (cached in `__pycache__` afterwards), so compare the `build mosaic` line of the second run.

**Measured on one real line** (2.1 GB JSF, 12-core Windows PC, Numba 0.68.1, default options): 149.2 s with the NumPy engine and one tile
at a time, 128.6 s with `--workers 4` (GeoTIFF byte-identical, same peak memory of 6.7 GB), 96.6 s with `--workers 4 --engine numba`
(build mosaic 44.9 s to 20.6 s). That first numba run used the compiled navigation smoother too, and its mosaic was **not** byte-identical:
18 of 2.6 billion pixels differed (9 pairs of neighbours, at most 22 grey levels). The compiled smoother agrees with the NumPy one to
rounding, not bit for bit, and a track that differs in its last digits moves a few samples into the next pixel. So `--engine numba` now
leaves the smoother in NumPy (it saved about 4 s) and `--nav-numba` turns it on. Checked on the same 2.1 GB line with the new code
(`--workers 4 --engine numba --zlib-level 1`): 84.5 s in total (read headers 2.4 s, gain conditioning 37.2 s, build mosaic 22.8 s, write 15.2 s),
peak 6.0 GB, and a pixel comparison with the first default-engine mosaic found 0 differing pixels of 2,638,577,694 (the files differ in
bytes only because of the compression level). One line and one run, so compare the first mosaic of any new kind of data the same way.

## Several tiles at once (`--workers`)

Long lines are built tile by tile (see above) and the tiles are independent, so they can be built by several threads at once:

```
python -m sidescan --workers auto --engine numba --profile mosaic LINE.jsf --stream HF --pixel 0.1 -o out
```

`--workers N` sets the number of threads (`auto` = the CPU cores, at most 16; default 1). The tiles and their order are the same for any
number, which the tests check. With `--engine numba` the threads run in parallel for real (the compiled loop does not hold Python's
lock); with `numpy` they overlap only where NumPy releases it. Measured here (2 cores, the 4088-ping L300 line): the build stage went
from about 11 s to about 9 s with two threads and the NumPy engine, GeoTIFF byte-identical. How it scales on 12 cores with numba is not
measured yet. The same `--workers` also draws and compresses the output tiles of the GeoTIFF in several threads and works out its
colour range with several threads (the file is byte-identical for any number; on the sandbox's 2 cores the write stage went from about
1.9 s to about 1.1 s). Gain conditioning is still single-threaded (two sides at most).

## Faster gain steps (`--fast-gain`)

`mosaic --fast-gain` averages the range bins to the mosaic cell (pixel / 1.5) *before* the stripe and gain steps, as the quick-look map
does, so ping equalisation, destriping, EGN and the angle flattening work on several times fewer bins. It is a different order of
averaging and gain, so the picture is almost but not exactly the same: on the 4088-ping L300 line (0.1 m) 36 % of the cells were
identical grey levels, 98 % within 3 levels, the mean difference 1 level (maximum 41, near edges and targets), the covered cells the
same. There it cut the gain stage from 10.5 s to 6.1 s and the peak memory from 3.3 GB to 2.2 GB (one run each, so rough). Without the
switch nothing changes. Judge the picture on one of your lines before using it for a deliverable.

## The command-line mosaic reads the line in blocks

`mosaic` (and `merge`) no longer read every ping into memory first. The file is read twice, first the headers, then the pings of the
chosen stream in blocks that are conditioned as they come, so the slant-range data of the whole line never exists at once (what the
window already did). The GeoTIFF is the same, byte for byte (tested, and on the L300 line); only the memory differs. On the sandbox's
L300 line the peak went from 3.3 GB to 2.2 GB, and with `--fast-gain` from 2.4 GB to 1.1 GB. `--load-all` reads every ping first, the
old way; `--all` (non side scan subsystems) does too.

## LF and HF instead of sub20 and sub21

The two EdgeTech side scan channels are shown as **LF** (low frequency, subsystem 20) and **HF** (high frequency, subsystem 21) in the stream box of
the waterfall window, the file table, the Properties panel, the contact attributes and exports, the contact report and the command-line messages.
Wherever a stream is typed or picked, `LF` and `HF` (any case, also followed by the frequency) are accepted as well as the file's own name, so
`--stream HF`, `--stream sub21` and the old command lines all work; for other file types `LF` / `HF` mean the lowest / highest frequency in the file.
Inside the program, and in what is saved (contacts, bottom tracks, cache, output file names such as `line.sub21.mosaic.tif`) the stream keeps the
file's name, so existing projects and contacts are unchanged. Streams of other names (XTF `f125`, `f410`) are shown as they are.

## Long lines and memory (streaming ingest, tile-by-tile export)

* **Reading.** The map and the waterfall window no longer hold every ping of the file. A first pass reads the headers only (positions, ranges, the
  per-ping numbers: a few MB), a second pass reads only the chosen stream's pings (the other frequency is not even read from disk) and resamples
  each one straight into its row. The gain steps that need the whole line run on blocks of rows (slant-to-ground, bottom pick, range decimation) and
  only the small decimated result is kept. The result is identical to the older whole-array path (checked on L300 and in tests; the file changing
  between the two passes is detected and reported). Measured on the 499 MB L300 line (2-core sandbox, so absolute times differ on your PC): the
  peak memory of processing the line for the map went from about 2.1 GB to about 0.5 GB; the price is two more sweeps for the bottom pick
  (on one real 2.1 GB line on a 12-core PC these sweeps were about 30 s of the 45 s of gain conditioning, before the second speed pass in `docs/speed2.md`; the old figure of about 1 s per 500 MB was wrong). Opening a waterfall window still peaks at about 2-3 GB, because it keeps full-resolution arrays.
* **Writing.** `mosaic` builds the picture and writes the GeoTIFF one 512 x 512 tile at a time when the line's box is over about 50 million pixels
  (`--tiled auto`, the default; `--tiled yes` / `no` forces it). The colour range is worked out over the tiles (the same cells as the dense
  mosaic), every tile is rendered by the same rule as the dense export (all bit depths, palette, background, transparent, crop) and compressed
  straight into a tiled GeoTIFF (BigTIFF when it may pass 4 GB). On L300 at 0.1 m (99 million cells) the 8-bit file has the same pixels as the
  dense export (0 of 98.9 million differ; the float file agrees to 1e-7 relative, rounding of the sums), the build is also faster (40 s against
  61 s for the whole command) and the peak went from 4.7 GB to 3.3 GB. What is left of that peak is the command line still reading all pings of the
  file into memory before it starts (it does not use the streaming read yet). A `--png` is a whole picture and stays dense. The file layout
  differs (tiles instead of strips); GIS software reads both.

## Loading speed (quick-look map)

Settings > Gain has **Fast quick-look**, on by default. The quick-look map is a few hundred pixels wide, so the ground-range bins are averaged to the
map cell right after the slant-to-ground step, before the stripe and gain steps, which then work on 5-20 x fewer samples. The EGN gain profile (smoothed
over 2 m anyway) is worked out on block means and applied at full resolution, the bottom is detected only on the columns around it, and the angle
correction uses a faster median. Measured on the 499 MB L300 line, one process, same machine: whole line 21-23 s before, 10-11 s now; bottom picks identical;
EGN differs by 0.016 dB (std); the quick-look data differ from the full-resolution path by about 0.4-0.5 dB rms, with slightly less residual striping.
The sandbox has 2 cores and noisy timings, so expect different absolute times on your PC. Mosaic export, waterfalls and contact pictures always
use the full resolution; untick the box to get the quick-look at full resolution too.

## Quick-look pixel on long lines (tiled quick-look)

The quick-look map used to take its pixel from the *bounding box* of the line (8 million cells). A long line at an angle (a 3 km B10-type line) fills only
a small part of its box, so the pixel came out at about 1 m and the map looked soft next to SonarWiz. The quick-look is now built and stored in tiles of
512 x 512 cells and only the tiles with data are kept, so the pixel follows the *swath area* (track length x both sides) with a budget of 12 million
covered cells, down to 0.25 m (Settings > Overview pixel still overrides it). A 3.6 km diagonal line with 200 m range comes out at 0.36 m instead of
1.05 m; a 1.2 km line at the 0.25 m floor. Each tile is worked out on its own with a small border for the hole filling, and the result equals the dense
mosaic to float rounding (checked cell by cell on the L300 line); the number of interpolation steps between two pings now depends on that pair alone, which
changed the dense mosaic by less than 0.1 % (correlation 0.999). Measured, one process: the 3.6 km synthetic line (L300 repeated, 12 264 pings) builds in
about 5 s at 0.36 m and holds about 55 MB (levels + picture); drawing the whole line at once takes about 0.4 s (0.6 s with a colour scale), zoomed in about 0.06 s.
Merging lines makes a dense copy of the levels, so very long lines need memory there. The exports and the command line build the mosaic tile by tile when the line's box is large (see "Long lines and memory").

## Automatic grey range (map)

The automatic colour range is now set around the median (3 robust sigmas either side, from the quartiles of each half, inside the 0.5-99.9 % of the data) instead of
the 1-99 % of the data. The long tail of shadows used to stretch the range so that the seabed filled about 20 of 255 grey levels (median near white); now it fills
about 60 and sits at mid grey, which is most of the difference in crispness against a contrast-stretched picture. A colour scale you saved earlier keeps its range:
press the auto-range button (or choose Auto) to use the new one.

## File Manager (File > File Manager…)

One window for everything loaded. The table has a row per file: state (raw / processed / queued / error), format, stream and kHz, pings, size, quick-look pixel, a
summary of the gain, of the navigation (position source, filter, heading source) and of the bottom tracking, the number of manual navigation edits, and a last
column that lists which settings differ from the ones in the settings panel now. Pick a row to see the details below: the source file (folder, size, start and end,
streams), the processed line, every navigation setting and result (fixes rejected, 1-sigma, heading minus course, pitch, edits), the bottom tracking and the
whole gain chain.

Each line stores the settings it was processed with, so the manager shows what was really used, not what the panel says now. Buttons: **Show on map**
(double-click does the same), **Use these settings in the panel** (puts that line's settings back into the settings panel), **Process again with these
settings** / **with the panel settings**, **Open folder**, **Remove from the list** and **Export table (CSV)…** (the table plus one column for every recorded
setting, for a report). Lines processed before this version have no recorded settings; process them again to record them (the cache was renewed for this).
The window follows the work: it refreshes while files are processed, selected or removed.

## Linear amplitude steps (as SonarWiz)

The SonarWiz grey scale is in amplitude (its Min / Max are amplitude numbers and the grey steps are equal in amplitude). The Colour scale dialog now has
**Linear amplitude steps**: the grey (or palette) steps are then proportional to the amplitude between Min and Max, which stay in dB here (the dB of the
amplitude ratio, e.g. -9 to +6 dB is a 0.35 to 2 x range around the median amplitude). Off (the default) keeps equal steps in dB. It applies to the map and to
exports that use "Same as the map view" (command line: `--linear`, with `--range` still in dB); the waterfalls keep their dB mapping. Amplitude steps give shadows
and bright returns a harder, more contrasty look; the sand stays mid grey.

## Library modules for the survey suite (not yet in the command line or the window)

These are building blocks for the later suite. They have tests, but no command or button uses them yet.

* `sidescan/geodesy.py` (notes in `docs/geodesy.md`): ellipsoids, transverse Mercator and UTM (with the Norway/Svalbard zones), ECEF, Helmert
  datum shifts in both sign conventions, geodesics on the ellipsoid, a `Route` with KP and `position_at_kp`, and a `CustomCRS` saved as JSON.
  Checked against published worked examples (EPSG, Geoscience Australia, Karney's test set); no JUPEM / GDM2000 parameters are stored: official
  values have to be entered by the user. Not done: Hotine oblique Mercator (RSO / BRSO grids).
* `sidescan/vectorio.py` (notes in `docs/vector_formats.md`): contacts, lines and polygons as GeoJSON, CSV, GPX, KML/KMZ, Shapefile, DXF R12 and
  GeoPackage, read and write, with a geometry validator. Written against the specs, but not yet opened in QGIS, ArcGIS or SonarWiz.
  Only WGS84 UTM is converted (no datum shifts).
* `sidescan/safefile.py`: a damaged contacts or bottom-pick sidecar is copied to `<file>.damaged-<date time>` before it is replaced.
* `docs/audit.md`: what the bug audit found, what was fixed, and the risks that are still open.

## Sub-bottom profiler lines (`sbp`)

```
python -m sidescan sbp "C:\SSS Kits\data\line1.sgy" --pick-csv
python -m sidescan sbp "C:\SSS Kits\data\line1.jsf" --export-segy line1.sgy
```

Reads a SEG-Y (`.sgy`, `.segy`; rev 1 and the common rev 2 formats, either byte order) or the sub-bottom subsystem of a JSF file, prints what it
found (traces, samples, sample interval, delay, position and time range, the first lines of the SEG-Y text header), picks the seabed (first pass:
the strongest reflector, kept continuous), and writes `<file>.sbp.png`, a section with the pick drawn on it. `--pick-csv` also writes the pick
(trace, time, position, two-way time, depth at `--velocity`, default 1500 m/s); `--export-segy` writes the traces as SEG-Y (to convert a JSF).
Long lines: `--step N` reads every N-th trace, `--max-traces N` the first N. Picture: `--domain depth`, `--no-gain`, `--agc MS`, `--range-db`,
`--cmap`. Seabed pick: `--min-ms` skips the direct pulse, `--max-ms` skips the multiples.

Tested on synthetic files only, never on a real SEG-Y or JSF sub-bottom line. Where a file does not read right, send the printed summary (and, if you
can, the first 3600 bytes of the SEG-Y) so the reader can be fixed. The JSF start depth is taken as a delay and the JSF sound speed field is not used:
both are unconfirmed for sub-bottom. Details of the data layer: `docs/sbp.md`.

### Sub-bottom window: correct the seabed pick by hand (`sbpgui`)

```
python -m pip install PySide6
python -m sidescan sbpgui "C:\SSS Kits\Data\WERRIBEE-S2A1_05-OS-B4-L150.001.jsf"
python -m sidescan sbpgui --selftest "C:\SSS Kits\Data\WERRIBEE-S2A1_05-OS-B4-L150.001.jsf"
```

A window with the section, the automatic pick on it, and tools to correct it: **Draw** (drag along the seabed), **Polyline** (click points,
double click to finish), **Restore** (drag a range to get the automatic pick back), **Snap to reflector** (pulls what you draw onto the strongest
reflector near it), smooth, fill gaps, undo and redo (Ctrl+Z, Ctrl+Y). The pick is saved beside the data as `<file>.sbppick.json` (Ctrl+S, and
automatically every minute); the data file is never changed. **Export CSV** writes the pick with an `edited` column. Needs PySide6
(`pip install PySide6`); the rest of the toolkit does not. **Status: the editing logic is tested without a screen; the Qt window itself had not
been run when it was written. Run `--selftest` first and send the output if anything is marked FAILED.** Details: `docs/sbp_gui.md`.

## Speed pass on the conditioning stages (`docs/speed.md`)

The seabed pick, the angle flattening, destripe, nadir fill and the navigation filter were rewritten to be faster with the same numbers: the old
code is kept in `tests/test_speed_ref_*.py` and the new code must equal it bit for bit (the Numba Kalman loop, used with `--engine numba`, agrees
to about 1e-15 relative instead). Measured only on synthetic data on 2 cores (30000 pings x 4000 samples per side, whole `condition()` chain
20.7 s to 8.5 s, angle flatten 12.9 s to 1.6 s); the speed on a real line on a 12-core PC is not measured yet. Row blocks run on up to 6 threads
(`SIDESCAN_ROW_THREADS`; `SIDESCAN_THREADS=1` switches the threads off). With several lines at once (`mosaic` with `--jobs`) set
`SIDESCAN_ROW_THREADS=1` so the lines do not fight for the cores. The compiled Kalman loop has never been run under Numba here; if it fails to
compile the code falls back to NumPy.
