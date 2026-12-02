# Sub-bottom window (`sbpgui`)

```
python -m pip install PySide6
python -m sidescan sbpgui [FILE.jsf|FILE.sgy] [--subsystem 0] [--step N] [--max-traces N] [--velocity 1500]
python -m sidescan sbpgui --selftest [FILE] [--selftest-png FILE]
```

## Why

The automatic seabed pick (`sbp`) follows the strongest continuous reflector. On one real line (`B4-L150`) it left the seabed over 246 traces
at the far wall of a steep trough. No setting of the automatic pick fixed that, so the window starts from the automatic pick and lets you
correct it.

## Using it

* **Draw**: press and drag along the seabed. When you let go the pick follows the line you drew between the first and last trace of the stroke.
* **Polyline**: click points; double click or Enter finishes, Esc cancels.
* **Restore**: drag a range of traces; the automatic pick comes back there.
* **Snap to reflector** (checkbox, window in ms): what you draw is pulled to the strongest envelope sample within the window of your line
  (with a fraction-of-a-sample refinement and a 5-trace running median), in the same undo step as the drawing. So a rough line along the seabed
  ends up on it.
* **Smooth view**, **Fill gaps**, **Snap view**, **Restore view**: act on the traces that are in the window.
* **Automatic pick...**: run the pick again with an earliest/latest time, optionally guided by the recorded altitude. Stretches you edited keep
  their picks.
* Wheel = zoom (Shift: time only, Ctrl: traces only); right or middle button drag = move; arrow keys move, `+` / `-` zoom, `F` fits the whole line.
* Axes: two-way time (ms) on the left, depth below the sonar at `--velocity` on the right, distance along the line and trace number below. The
  status line shows the trace, distance, time, depth, the pick and the recorded altitude under the cursor.
* Display panel: time-varying gain, dynamic range, AGC window, colours; **Apply** makes the picture again.

Cyan = picks you changed, yellow = the rest; **Show automatic pick** draws the automatic pick dashed.

## Files

* `<data file>.sbppick.json` beside the data: the pick, the automatic pick, and which stretches were edited. Written with Ctrl+S and
  automatically every minute while there are changes; the data file is never written. Opening the line again loads it. A pick file for a
  line with a different number of traces (for example read with another `--step`) is not used, and a pick file that cannot be read is copied
  to `<file>.damaged-<date time>` first.
* **Export CSV**: `trace, time_utc, x, y, twt_ms, depth_m_at_<velocity>, edited` (the columns of `sbp --pick-csv` and `edited`).

## What is tested, and what is not

Tested without a screen (`tests/test_sbpedit.py`, `tests/test_sbpsession.py`): every edit, undo/redo, snapping, the pick file and its error
cases, zoom and pan arithmetic, the picture, opening a SEG-Y and saving. `tests/test_sbpqt.py` drives the real window offscreen with synthetic
mouse events; it is skipped when PySide6 is not installed, and **it had not been run when this was written**. `--selftest` does the same on
your machine: it prints `ok` or `FAILED` for each step and writes a picture of the window. A real mouse and a real screen are not covered by
any test.

Limits: the picture is averaged to at most 4000 columns by 1600 rows (zooming does not add detail beyond that); snapping needs the envelope of
the whole line in memory (traces x samples x 4 bytes; a line over 1.5 GB asks for `--step`); the section is shown in two-way time only.

## Seabed depth

When the file has the sonar's own depth (JSF: the pressure depth in each ping, `sensor_depth_m`), the CSV gets two more columns before
`edited`: `sensor_depth_m` and `seabed_depth_m` = sensor depth + `velocity x twt / 2`, the depth of the pick below the sea surface. The status
line shows the same for the pick under the cursor. `sbp --pick-csv` writes the same columns. Not corrected for tide, for any offset between
the pressure sensor and the transducer, or for a sound speed other than `--velocity`; the JSF depth field (offset 136, millimetres) is taken
as the sonar's depth, which is unconfirmed against another source. Check it against the multibeam before relying on it.
