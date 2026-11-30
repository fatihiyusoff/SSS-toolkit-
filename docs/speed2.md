# Speed, second round: the header pass and the three sweeps

All numbers on this page are **synthetic and from a 2-core Linux sandbox** (Python 3.13, NumPy 2.5, SciPy 1.18, no Numba, the file in the
operating system's cache). They show what changed relative to the old code on the same machine; they are not a prediction for the
12-core Windows PC, where the per-message cost of Python and the system calls (and the lock around `np.interp`) weigh more than they do
here. Nothing here was measured on a real line.

The output is unchanged: every GeoTIFF below is `cmp`-identical to the one the old code writes.

## What the real profile said

One real JSF line, `mosaic LINE.jsf --stream HF --pixel 0.1 --fast-gain --workers auto --engine numba`: 87 s, of which the header pass
8.8-14.5 s and gain conditioning 45 s, where the named stages (ping equalise, destripe, EGN, angle flatten, nadir) add up to 13 s. The other
~30 s are the three sweeps over the file (two for the bottom pick, one for the ground-range conversion), each of which decoded every ping
again through `jsf.read_pings` (one Python call, three small file reads and about 30 `struct` calls per message), resampled it onto
the range grid, and then converted it with one `np.interp` call per ping, which holds the interpreter lock.

## What was changed

1. **Header pass** (`jsf.scan_sonar`, `jsf.heads_from_scan`, used by `jsf.read_pings(path, headers_only=True)` and so by
   `streaming.open_source`). The file is walked in 16 MB reads instead of three small reads and a seek per message, and the 240-byte
   headers of all the pings are decoded together with array operations (a structured dtype over the headers). The walk makes the
   decisions of the message reader: resynchronise on the next marker after a bad marker or size, stop (with the same warning) at a message
   that runs past the end of the file, skip other message types and subsystems without looking. The `Ping` objects have the same values and
   the same Python types (checked field by field), the same warnings come out in the same order. A file object, a project container
   (`.ssd`) or a call with `max_pings` still takes the old message reader.
2. **Data sweeps** (`streaming.StreamReader.fill_blocks`, used by `WaterfallPlan.fill`). `read_stream()` now returns an iterable that
   still yields `Ping` objects one by one (the old route, for XTF, containers and anything unusual) but that `plan.fill` recognises: for a
   JSF stream it takes the offsets and sample counts the header pass already found, reads the bytes of a whole row block in a few large
   reads (messages of the other frequency that lie between are read along up to 256 KB, otherwise skipped), checks each message header
   against the headers it came from (marker, type, subsystem, channel, ping number, size; a mismatch is "the file changed between the two
   reading passes", as before), and converts the samples straight into the rows of the block (`uint16`/`int16` times the weighting
   factor in float32, as before; analytic formats by `hypot`). A ping whose range start or step does not fit the grid is converted to a
   `Ping` and given to `processing._resample`, so those rows are resampled exactly as before. The data pass is used only while the file's
   size and modification time (and the trim sidecar's) are what they were at the header pass.
3. **Reading ahead.** For a line of more than one block the next block is read from the disk on a thread while the caller works on the
   current one. The thread only waits for the disk (it decodes nothing), at most one block ahead (a few tens of MB, and only if a block
   is at most 64 MB of the file; a whole line in one block is read run by run).
4. **Slant to ground, compiled loop** (`kernels.interp_ground`, used by `processing.slant_to_ground` only with `--engine numba/auto`).
   The same arithmetic as `np.interp` for every ping (segment found by stepping forward, `slope * (x - xp[j]) + fp[j]` in float64, its NaN
   fallbacks, `left=right=nan`), as a Numba loop that does not hold the interpreter lock, run on the row-block threads of
   `kernels.run_blocks`. Before its first use it is run on a small case with the awkward values (outside the range on both sides, NaN
   samples, the last point) and compared bit for bit with `np.interp`; if the compiler or the platform disagrees, or compiling fails, the
   numpy loop is used and a warning says so once. **This loop could not be compiled or timed in the sandbox** (no Numba). It was checked as
   plain Python (`--engine python`, the engine of the tests): identical to `np.interp` on 140,000 cells including NaN samples, `x` on a
   sample and on the last sample. Its speed on the PC is unmeasured.
5. **Row blocks for threads.** The bottom pick gave a thread at least 2048 rows, so the 768-row blocks of a sweep ran on one thread; they are now split down to 128 rows per thread (`_PASS_SPLIT_ROWS`), and `decimate_range` works on row blocks on the same
   threads (smaller temporaries per block). With one row thread nothing changes; the picks and the averages do not depend on the split
   (tested for splits of 1 to 100,000 rows and 1 to 4 threads).

## Before and after (synthetic line, sandbox)

The synthetic line: 35,000 pings, two frequencies (1,500 and 3,000 samples per side), 669 MB; `--stream HF --pixel 0.1 --fast-gain`.
Stage timer of the two stages concerned, minimum of 3 runs, old and new interleaved. `--workers` only sets the mosaic tile threads, so
these two stages should not depend on it (they do not, beyond noise); both settings are listed as asked.

| stage, seconds                          | --workers 1 before | after | --workers 2 before | after |
|-----------------------------------------|-------------------:|------:|-------------------:|------:|
| read headers (header pass)              | 2.4 | 1.0 | 2.6 | 1.0 |
| gain conditioning, total                | 19.6 | 16.3 | 19.5 | 15.2 |
| of which the named stages (unchanged)   | 10.6 | 10.4 | 9.9 | 10.1 |
| of which the three sweeps (not covered) | 9.0 | 5.9 | 9.6 | 5.1 |

The timing noise of this machine is about 10-20% (the EGN stage alone moved between 2.7 and 4.7 s between identical runs), so read the
table as "the header pass is about 2.4 times faster, the sweeps about 1.5 to 1.9 times".
One header-pass and sweep measured separately, file in cache: header pass 2.2 s to 0.85 s; filling the row blocks of one sweep (read and
decode, no thread) 1.4 s to 0.45-0.6 s.

Whole command (single runs, so noisier; the mosaic and write stages are not part of this work):

| line | before total | after total | before: headers + conditioning | after: headers + conditioning |
|------|-----:|-----:|-----:|-----:|
| 35,000 pings, `--workers 1` | 107.0 s and 108.1 s (two runs) | 96.7 s | 2.5 + 15.8 and 2.9 + 18.1 | 1.1 + 13.0 |
| 15,000 pings (287 MB), `--workers 1` | 49.2 s | 47.2 s | 1.0 + 9.4 | 0.6 + 5.9 |
| 15,000 pings, `--workers 2` | 38.4 s | 35.4 s | 1.3 + 8.2 | 0.4 + 6.1 |

(`--workers 2` on the 35,000-ping line was killed by the sandbox's 8 GB limit, old code and new code alike, so the 15,000-ping line is
used for it.) The peak memory is the same within the noise of the stages that set it (2.4-2.6 GB for the two stages on the big line,
1.18 GB on the 15,000-ping line, whole-command peak 6.1 GB at the write stage on the big line before and after); the new code adds a
16 MB read buffer in the header pass and, in the sweeps, up to three raw row blocks (about 20 MB each here) while the next block is read.

## What was identical, and how that was checked

* GeoTIFFs, `cmp`: the 35,000-ping line with `--workers 1`; the 15,000-ping line with `--workers 1` and `--workers 2`.
* A matrix of 22 command lines on small synthetic JSF and XTF lines (`tests/synth.py`), old tree (a `git archive` of the commit before) against
  the new tree, byte for byte, logs included: default (streamed) path, `--fast-gain`, `--stream sub21` / `HF` / `LF`, `--nav-edit none`,
  `--workers 2`, `--tiled yes`, `--load-all`, `--stride`/`--max-pings`, `--gain-method tvg+egn`, `--bottom header`, `--nadir-m --nadir-fill`,
  an XTF line (padded, and with the port channel stored reversed), a JSF line with a trim file, and a JSF line cut off inside a message.
* The conditioned arrays of the big line (port samples, starboard samples, altitude, range grid) hash to the same value before and after.
* `tests/test_speed2_read.py` (136 tests): the header pass against the message reader it replaces (still in the package, taken with a
  file object): every field and Python type and the log lines, on the synthetic line, on files with every data format and weighting, bad
  sound speed, no position, protocol < 8 times, a range that changes ping by ping, files cut at 18 places, 12 randomly damaged files
  (garbage, insertions, deletions: resynchronisation), read blocks of 300 and 5000 bytes; the data pass against the old route (plan.fill
  from a list of `Ping` objects) for chunk sizes 1 to 10,000, both frequencies, `stride`, `max_pings`, `max_range_m`, a trimmed line, a cut
  line, read runs of any size, rows that need interpolation; a changed file or trim is noticed; the reader thread stops with its consumer and
  hands its errors over; a container and an XTF line take the old route; the conditioned line is the same on both routes.
* `tests/test_speed2_proc.py` (222 tests): reference copies of the old `slant_to_ground` and `decimate_range` and `np.array_equal` / byte
  equality against the new ones (both engines, 1 and 3 threads, float32 and float64, NaN samples and altitudes, an altitude of 0 and infinite,
  x on the samples, a range that is not increasing); the bottom pick for any split; whole `mosaic` commands on the fast route, on the old
  route (`SIDESCAN_SLOW_READ=1`) and with the plain-Python engine.
* The whole suite, `python -m pytest -q -p no:cacheprovider`: 1370 passed, 3 skipped, 1 expected failure at the end (the start of the work: the same 3 skipped and 1 expected failure, no failures).

`SIDESCAN_SLOW_READ=1` in the environment turns the new data pass off (the header pass has no switch: a file object takes the old reader).

## What did not help

* **A vectorised replacement for `np.interp`.** For the slant-to-ground conversion (every ping its own x): exact (`np.array_equal`) but
  2.4 times slower on one thread (25 to 60 microseconds per ping), because `np.interp` is a tight C loop and the array version needs about
  20 passes and four gathers. For resampling a ping onto a shared grid (one segment index for all rows): also exact, 3.6 times slower
  (13.6 ms to 48.8 ms for 768 rows). Not used; `np.interp` stays, and the compiled loop above is the only way found to run it on several
  threads (a test with two threads on `np.interp` gave 0.28 s against 0.34 s for one, so it does hold the lock).
* **Hoisting `g*g`, the block `x` and the float64 conversion out of the per-ping loop**: no measurable change (19.5 ms against 20.0-21.4 ms
  for 768 rows); reverted.
* **Decoding on the read-ahead thread.** It gained 3.6 s in the block waits but cost it back: with the thread decoding, the `np.interp` loop
  of the main thread (which holds the interpreter lock) slowed from 1.8 s to 3.4 s. The thread now only reads.
* **A memory map of the file.** Not tried in the end: on Windows the pages a map touches count in the process's working set, so the peak
  that `--profile` reports would grow by the size of the file, against the instruction to stay near the present peak.
* **A cache of the decoded blocks between the sweeps.** Not needed: the file already is the compact (2 bytes per sample) cache, and decoding a
  block from it costs about 0.4 s per sweep now; a float32 copy would be 840 MB for this line.
* **Merging the first bottom-pick pass with the second.** Not done: the second pass needs the first pass's picks median-filtered after
  filling NaN gaps from the nearest valid pick (a gap can be any length), and the last sweep needs the final altitude, which is filtered
  after a test of the whole track (`np.isfinite(track).all()`); an identical result would need the whole line first.
* **Strided views for the decode** (one operation per run of equally spaced messages): the layout of a real file (NMEA and attitude
  messages between the pings) decides whether it applies; an estimated 0.25 s per sweep at most here, so not done.
* **Other float64 intermediates and `astype` copies**: the `astype` in the message parser is gone with the parser. In `decimate_range` the
  copy of an already float32 array is dropped (`copy=False`); making its division float32 would be exact (division is correctly rounded in
  both widths) but not for results in the subnormal range, so it was left alone.

## Left as it is

What remains is the numpy and SciPy work of the bottom pick (about 1 s per line here), the `np.interp` loop (about 2 s here, 1 per side),
the averaging of range bins (about 1 s) and the named gain stages (about 10 s); on the PC the compiled loop and the thread split of the
pick and the averaging are what should change the picture, and that is exactly what could not be measured here.
