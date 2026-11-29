# Audit notes

Found by trying to break the package with damaged and unusual input. Confirmed defects have a strict `xfail` test in
`tests/test_audit_*.py` (the test name is given); when one is fixed its test starts to pass and the marker must be removed.
Everything under "risks" is not pinned by a test; the last column says how to confirm it.

## Confirmed defects

**Status:** all but the last row are fixed (their tests no longer carry `xfail`). The damaged-sidecar fix keeps a copy as
`<sidecar>.damaged-<date time>` before the file is replaced (`sidescan/safefile.py`); a worker process that dies in a batch
(out of memory) is now reported with a hint to lower `--jobs`; that last path is not tested. The `uint16` cell count is a known
limit that stays: the Numba kernel wraps it on purpose, and changing it has to be tested compiled on the user's PC.

| Where | What happens | Test |
|---|---|---|
| `jsf.iter_messages` (`head_bytes` path), used by `streaming.open_source` | A recording that stops inside the samples of its last sonar message (power cut, disk full, copy in progress): the header pass counts that ping, the data pass drops it, and the default `mosaic` / `merge` / GUI load stops with "the file changed between the two reading passes". `--load-all` works. | `test_truncated_last_sonar_message_streams_like_it_reads` |
| `xtf.read_pings` | Port/starboard storage order is decided from the first 120 channel-pings only. If the header altitude is 0 there, nothing is decided and the whole file keeps the mirrored port side (logged at info level only). | `test_xtf_port_orientation_when_altitude_starts_late` |
| `processing._resample` | An empty ping (header, no samples) whose range step differs from the grid reaches `np.interp` with no points: `ValueError`, the whole line is lost. With the normal header it is a blank row. | `test_empty_ping_with_a_zero_sample_interval_does_not_abort_the_line` |
| `processing.slant_to_ground` / `gain.condition` | A line with no bottom pick (flat noise, dead sonar) fails with `arange: cannot compute length`, also when the header altitude is present. `--bottom header` or `--bottom-fixed` works. | `test_no_bottom_gives_a_message_about_the_bottom` |
| `cli._cmd_mosaic_batch` | The in-process path (`--jobs 1`, `--workers 1`, one core) only catches `ValueError`/`FileNotFoundError`/`OSError`. A `SystemExit` raised for one line (`--heading nmea` on an XTF, or on a JSF without RMC/VTG) ends the batch; later lines are not run. In the process-pool path the exception comes out of `fu.result()` the same way and the summary is lost. | `test_batch_one_line_ending_in_system_exit_does_not_stop_the_rest` |
| `contacts.ContactSet.load` | Any `TypeError`/`KeyError`/`ValueError` gives "no contacts": one contact missing a field hides all of them, a half-written file looks empty, and the next save overwrites the file with no backup. C001 is then issued again. (`bottom._read_all` does the same for the bottom-track sidecar.) | `test_one_malformed_contact_does_not_hide_the_others`, `test_damaged_sidecar_is_not_silently_overwritten` |
| `contacts.to_geojson` | A contact with NaN lat/lon is written as `NaN`, which is not JSON. | `test_geojson_with_a_nan_position_is_valid_json` |
| `mosaic._accumulate` | The per-cell sample count is `uint16`. About 44 000 pings in one place (fish stationary for 3 h at 4 Hz) wrap it and the cell values are wrong. Not met in normal lines. | `test_many_pings_in_one_place_do_not_overflow_the_cell_count` |

## Checked and fine

Zero-byte file, truncated JSF/XTF (at every kind of offset), trailing garbage, bad/negative/tiny length field, single ping,
midnight rollover (JSF and XTF, trim by time of day), `.ssd` round trip of truncated/garbage/XTF files, UTM 47/48 boundary
(each line gets its own zone, `merge` projects into the first line's), equator crossing, southern hemisphere, NaN gap and
repeated fixes in the track, U-turn, heading around north, lines of 5 to 40 pings, a dead port or starboard channel,
non-overlapping lines in `merge` (tiled and dense), file names with spaces and non-ASCII characters in a batch, new output
folder, same name in two folders (refused before any work), one failing line (`ValueError`) in a batch with 1 and 2 jobs,
`split`/`join` byte for byte, unicode contact labels round trip (sidecar is ASCII JSON, so the missing `encoding=` is harmless).

## Risks (not pinned by a test)

* **Bad length field that overshoots the end of the file** (valid up to 64 MB): `jsf.iter_messages` reads to EOF, logs
  "truncated" and stops, so every later ping is lost (12 pings became 7 in a probe). It cannot tell this from a truncated last
  message without trying a resync from the next byte. Confirm: set the size of a middle sonar message to 300000 in a small file.
* **Nav edits are tied to one UTM zone** (`navedit.apply_to_track` raises). Lines near 102 E: edits saved while the line was in
  zone 47 make `mosaic --zone 48` / `merge` (which forces the first line's zone on the rest) stop with
  "nav edits are in UTM zone 47N but the track is in 48N". Confirm: build a track with `zone=47`, save edits, rebuild with `zone=48`.
* **Kalman filter refuses a stationary or constant-position line** ("need at least 4 distinct position fixes"); `--nav-method window`
  works. Also 2 or 3 pings. Clear message, no fallback.
* **`--max-range` below one pixel** (`mosaic --pixel 0.5 --max-range 0.3`, `merge`): `attempt to get argmax of an empty sequence`.
  `waterfall --ground --max-range` below the altitude gives the "arange" message above.
* **`mosaic *.jsf -o DIR` with one match** treats `-o` as a prefix (writes `DIR.tif`), with two or more as a folder. Documented in
  the help, easy to trip over in a script.
* **Case-insensitive duplicates on Windows**: `_expand_files` and the output-clash check compare strings, so `A.jsf` and `a.jsf`
  (or `.\a.jsf` and `a.jsf`) are two lines writing one output, in parallel processes. Confirm on Windows with both spellings
  and `--jobs 2`; fix with `os.path.normcase(os.path.abspath(...))`.
* **JSF time without `ms_today`** is whole seconds: 4 pings share a time and `build_track` gives them one position (the track moves in steps of
  one second of travel). Confirm with a file whose header word at offset 200 is 0.
* **`navfile.positions_for_pings`** returns the first/last fix for pings before the log or more than `max_gap_s` after a fix
  (it only uses the gap to decide whether to raise). The Kalman path de-duplicates them, `--nav-method window` follows the hold.
* **Worker processes** of the batch print JSF/XTF parser warnings straight to stderr (logging is configured only in the parent).
* `StoredFile`/`store.convert`: `mm.close()` in the `finally` raises `BufferError` on Windows if an exception happens while the
  numpy view of the map is alive, hiding the real error. Not reproducible on Linux.
