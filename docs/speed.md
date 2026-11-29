# Speed work: bottom pick, gain flattening, stripe removal, navigation filter

What was measured, what changed, what did not help, and what is **not** known. Every number below was measured on the
development sandbox (2 shared cores, Linux, Python 3.13, NumPy 2.5, SciPy 1.18, **no Numba**) on a **synthetic** line. The target
machine (Windows 11, 12 logical cores, Numba 0.68) was not available: its timings will differ, the threaded stages should gain
more there, and the compiled Numba kernel is untested.

## The rule: the result stays the same

Each changed function has its old version copied verbatim into `tests/test_speed_ref_*.py` (taken from the commit before this
work). `tests/test_speed_stages.py` and `tests/test_speed_nav.py` assert, on synthetic scenes (`tests/synth.py` scenes tiled to
a longer line, with holes, lost pings, NaN priors, odd altitudes), that the new function returns the same array:

| function | check |
|---|---|
| `processing._bottom_pass` / `detect_bottom` / `estimate_altitude` | `np.array_equal`, 1 and 2 threads, 97-ping blocks, 4 settings x 3 priors |
| `bottom.detect_threshold` / `bottom.detect` (all algorithms) | `np.array_equal`, 5 settings |
| `processing.destripe`, `gain_normalize`, `equalize_ping_gain` | `np.array_equal` |
| `gain.egn` (reduced, full resolution, robust, limited), `agc`, `apply_nadir`, `angle_flatten` (ground and slant range) | `np.array_equal` |
| `gain.condition` end to end (3 specs, with and without `bin_m`) | `np.array_equal` against the chain with the old stages patched in |
| `nav.filter_fixes`, NumPy engine, 9 option sets | `np.array_equal` on E, N, velocities, sigmas, weights, residuals |
| `nav.filter_fixes`, `python` engine (the loop kernel run uncompiled) | **not** bit for bit: `rtol 1e-9` (matrices are summed in another order than BLAS; measured differences about 1e-15 relative) |

So the only result that is not bit-identical is the loop kernel of the navigation filter, which is off by default
(`--engine numpy`).

## Where the time went (30000 pings x 4000 samples per side, 0.0375 m bins)

With `bin_m = 0.2` (a 0.2 m mosaic) the whole `gain.condition` chain, both sides, took **20.7 s** before, of which angle
flattening was **12.9 s** (62 %): a Python loop over pings run on two threads that fight for the GIL. The navigation filter
(`nav.filter_fixes`, 15000 s of USBL fixes on a 0.5 s grid) took **5.6 s**; a mosaic calls it two or three times per line.

## Before / after

Minimum of 3 runs, one side unless stated, produced by `python tests/test_speed_bench.py` (6 minutes, 2.5 GB). "threads" is the
number of row/column threads inside one stage (`SIDESCAN_ROW_THREADS`); the sandbox has 2 cores that other programs were also
using, so run-to-run noise is about +-25 %.

| stage | data | threads | before s | after s | speed-up |
|---|---|--:|--:|--:|--:|
| bottom pick, header prior (rise) | 30000x4000 | 1 | 0.54 | 0.28 | 1.9x |
| bottom pick, no header prior | 30000x4000 | 1 | 1.37 | 0.97 | 1.4x |
| bottom pick, threshold algorithm | 30000x4000 | 1 | 2.63 | 0.30 | 8.8x |
| bottom pick, threshold algorithm | 30000x4000 | 2 | 2.41 | 0.14 | 17x |
| destripe | 30000x3988 (full res) | 1 | 3.30 | 1.61 | 2.1x |
| destripe | 30000x797 (0.2 m bins) | 1 / 2 | 1.31 / 1.27 | 0.38 / 0.26 | 3.4x / 4.9x |
| EGN | 30000x3988 | 1 / 2 | 5.06 / 6.06 | 5.23 / 4.11 | 1.0x / 1.5x |
| EGN | 30000x797 | 1 / 2 | 1.60 / 1.99 | 1.99 / 1.62 | 0.8x / 1.2x (noise; see below) |
| angle flatten | 30000x3988 | 1 / 2 | 4.25 / 4.30 | 3.67 / 2.58 | 1.2x / 1.7x |
| angle flatten | 30000x797 | 1 / 2 | 2.01 / 2.07 | 1.44 / 1.14 | 1.4x / 1.8x |
| nadir fill (`nadir_fill`) | 30000x797 | 1 | 0.92 | 0.11 | 8.2x |
| nadir fill | 30000x3988 | 1 | 1.55 | 0.85 | 1.8x |
| nav `filter_fixes`, NumPy engine | 15000 s, 30000 steps | - | 5.60 | 3.90 | 1.4x |
| **`gain.condition`, both sides, `bin_m=0.2`** | 2 x 30000x4000 | 1 | **20.7** | **8.5** | **2.4x** |

The whole-chain gain is larger than the per-stage numbers of angle flattening suggest (12.9 s to 1.6 s inside the chain)
because the old loop was GIL-bound and the chain runs the two sides on two threads: they slowed each other down. The new code does
its work in NumPy/SciPy calls that let go of the GIL, so the two sides no longer fight.

Stages not in the table did not change: slant-to-ground (about 1 s per side, `np.interp` per ping), averaging of range bins
(`decimate_range`, 0.5 to 0.7 s per side), ping equalisation (0.2 s), TVG.

## What changed

* **Bottom pick** (`processing._bottom_pass`): the per-ping Python loop (two `argmax`, scalar indexing, 120000 calls for 30000
  pings) became array operations on blocks of 2048 pings (masked `argmax` for the steepest rise, a gather for the onset). Only the
  pings that have a search window are filtered. The block size and the thread count cannot change a pick (the filters are
  line-by-line and the column margin already existed).
* **Threshold bottom pick** (`bottom.detect_threshold`): a Python loop with `np.percentile` and `np.convolve` per ping, over a full
  smoothed copy of the waterfall, became: only the columns the windows use are smoothed; the 90th percentile of the reference
  windows is one `np.percentile(axis=1)` per window length; "`duration` samples in a row" is a cumulative sum.
* **Angle flattening** (`gain.angle_flatten`): the per-ping binning is one `bincount` per block (the sums of every (ping, bin)
  cell are added in the same column order as before, so they are bit-identical); the two `np.interp` and a power per ping are
  replaced for the first one by `_interp_shared` (the same arithmetic as `np.interp`, slopes shared by all pings of a block); the
  second `np.interp` stays per ping. The `(n, m)` float64 range matrix and the extra output copy are gone. Blocks run on threads.
* **Stripe removal** (`processing.destripe`): the running median over pings (window 61) of every range block is done as 1-D
  filters, one per column (SciPy has a fast 1-D path; the 2-D call took 0.7 us per value). 10 to 15 x faster for that line, the same
  values because a median is one of the window's own values. The block loops run on threads.
* **EGN, AGC, gain normalisation**: the running means over pings use `kernels.uniform_filter1d_blocks`, the same SciPy filter on
  blocks of columns on several threads (SciPy lets go of the GIL), and the block loops run on threads.
* **Nadir fill** (`gain.apply_nadir`): per-ping loop with `np.nanmean` and a warning context became array operations on blocks of pings.
* **Navigation filter** (`nav.filter_fixes`): the design rows of every fix and the heading constraint are built once; the
  Rauch-Tung-Striebel gains (`solve`) are solved for all steps in one batched call; the residuals are one array expression; the
  fixes of each step are read from an index array, not a dict. The arithmetic is unchanged.
* **Threads** (`kernels.run_blocks`, `blocks`, `row_workers`): a shared pool of at most 6 threads (half the cores; the two sides
  already use two threads), 1 when `SIDESCAN_THREADS=1`, or `SIDESCAN_ROW_THREADS=n`. A block cannot start another block (no pool
  waits for itself), a forked child makes its own pool. When you run many processes at once (`--jobs`), set `SIDESCAN_ROW_THREADS=1`
  so they do not oversubscribe the cores.
* `gain.condition`: slant-to-ground now runs the two sides one after the other. `np.interp` keeps the GIL, so on two threads they
  only waited for each other (2.26 s on two threads against 1.93 s serial for 30000x4000).

## Numba kernel (not verified compiled)

`kernels.kalman_rts` is the Kalman filter and RTS smoother as plain loops over 8 x 8 matrices, following the existing pattern
(`njit(cache=True, nogil=True)`, a NumPy fallback, a warning once and a fall back if compilation fails, the `python` engine
runs the same loop uncompiled). It is used by `nav.filter_fixes` when the engine is `numba`, `auto` (with numba installed) or
`python`. In the sandbox only the `python` engine could run, so:

* **verified**: the loop gives the NumPy result to about 1e-15 relative (`tests/test_speed_nav.py`, 5 option sets);
* **not verified**: that it compiles under Numba 0.68, and its speed. The NumPy path costs about 18 us per grid step and run now (47 us before; up to
  6 runs of the IRLS loop); a compiled loop over 8 x 8 matrices should take a small fraction of that, so a large gain is expected,
  but that is my estimate, not a measurement. `test_the_compiled_kernel_agrees_to_rounding` runs only where Numba is installed and fails
  loudly (it checks the engine did not fall back) if the kernel does not compile.

## What was tried and did not help

* **Column blocks for `uniform_filter1d` along the pings** (8 to 256 columns at a time, for cache locality): 0 to 15 % either
  way, within noise. Not used (the blocks are used for threads only).
* **Transposing to filter along contiguous lines**: 25 to 35 % faster for the filter itself, but it needs two full copies of the
  array (the line is already 1 to 2 GB). Not used.
* **Slant-to-ground without the `np.full` pre-fill and with `g*g` hoisted**: 0.946 s to 0.936 s. Reverted. A vectorised
  replacement for `np.interp` (index estimate, gather, compare) needs about 15 passes over the data and was estimated to be 3 x
  slower; `np.interp` per ping is the floor in NumPy. The only way past it is a compiled loop.
* **Threads for `np.interp` loops** (slant-to-ground): 0.108 s on one thread, 0.138 s on two (it keeps the GIL).
* **Strided sums in `decimate_range`**: 35 % faster, but only bit-identical for 2 to 7 bins per block (NumPy sums 8 or more in a
  different order) and the division has to stay in float64. Not worth the risk for 0.2 s per side.
* **Transposed sort in `nanmedian0`** (contiguous lines): 0.60 to 0.58 ms per window. No gain.
* **Fewer power evaluations in angle flattening** (the factor `10 ** (-dB/20)` is worked out on an 8 x finer grid per ping, 57 M
  powers for 30000 pings): the only way to cut them is to change the algorithm, which would change the result. Threads are the
  only lever, so single-thread angle flattening at full resolution gains just 1.2 x.
* **Folding the two axes of the Kalman filter into one 4-state filter**: the heading constraint couples them, so the 8 x 8 matrices
  are needed. The NumPy loop is at about 18 us per step after the clean-up; the rest is the number of small `@` calls.

## Not known

* The speed on the real machine (12 cores, BLAS and SciPy builds, Windows). The thread gains here were measured on 2 busy cores
  (1.5 to 2 x for the SciPy filters and the angle flattening); with 6 threads per stage they may be larger or limited by memory
  bandwidth.
* The compiled speed of `kalman_rts` (see above).
* Real data: the synthetic seabed has one bottom type, no rocks and no heave. The picks, medians and sums are the same
  operations on any data, but the time of the percentile and masked-argmax steps depends on the altitude spread.
* Bit-identity on another CPU or NumPy build: it holds here and rests on elementwise `log`, `log10`, `power` and `interp`
  arithmetic being the same for a block as for a single ping. The tests check it, so run `tests/test_speed_stages.py` on the
  target machine once.
